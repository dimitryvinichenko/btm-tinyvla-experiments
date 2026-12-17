import sys
from pathlib import Path
import torch
from methods import Policy,objective,sample
from btm.losses import btm_drift_loss,flow_map_loss
from btm.interpolants import Power

torch.set_num_threads(2)

def stats():
    import numpy as np
    return {k:np.full(n,v,np.float32) for k,n,v in [('act_mean',6,0),('act_std',6,1),('state_min',10,0),
        ('state_range',10,1),('feat_mean',64,0),('feat_std',64,1)]}

def test_official_losses_and_head_gradients():
    for method in ['btm-flow','btm-map']:
        torch.manual_seed(7);p=Policy(46,stats(),method).double()
        # A nonzero last layer also exercises conditional/backbone dependence for the map.
        if method=='btm-map':torch.nn.init.normal_(p.vel[-1].weight,std=.01)
        cond=torch.randn(5,64,dtype=torch.float64,requires_grad=True)
        clean=torch.randn(5,8,dtype=torch.float64);noise=torch.randn_like(clean)
        torch.manual_seed(19);s=torch.rand(5,dtype=clean.dtype)
        ours,_=objective(p,clean,cond,noise,s)
        # Official _sample_s uses default dtype. Match s generation exactly in float32.
        torch.manual_seed(19);s=torch.rand(5)
        ours,_=objective(p,clean,cond,noise,s)
        torch.manual_seed(19)
        ref=(btm_drift_loss(lambda x:p.head(x,cond),noise,clean,Power(2)) if method=='btm-flow'
             else flow_map_loss(lambda x:p.head(x,cond),noise,clean,Power(2)))/8
        assert torch.allclose(ours,ref,atol=1e-10)
        g1=torch.autograd.grad(ours,p.vel[-1].weight,retain_graph=True)[0]
        g2=torch.autograd.grad(ref,p.vel[-1].weight,retain_graph=True)[0]
        assert torch.allclose(g1,g2,atol=1e-10)
        assert torch.autograd.grad(ours,cond)[0].norm()>0

def test_map_jvp_is_action_direction_at_fixed_condition():
    torch.manual_seed(2);p=Policy(46,stats(),'btm-map').double()
    torch.nn.init.normal_(p.vel[-1].weight,std=.01)
    c=torch.randn(3,64,dtype=torch.float64);x=torch.randn(3,8,dtype=torch.float64);d=torch.randn_like(x)
    _,j=torch.func.jvp(lambda z:p.head(z,c),(x,),(d,))
    h=1e-5;fd=(p.head(x+h*d,c)-p.head(x-h*d,c))/(2*h)
    assert torch.allclose(j,fd,atol=1e-8,rtol=1e-6)

def test_freezing_keeps_condition_rows_and_counts_evaluations():
    class Field:
        method='btm-flow'
        def head(self,x,c):return -x+c[:,:8]
    c=torch.zeros(2,64);c[1,:8]=1
    x=c[:,:8].clone();x[1]+=2
    y,d=sample(Field(),c,x,dt=.2,eps=.1,max_nfe=100)
    assert d['nfe'][0]==1 and d['nfe'][1]>1
    assert d['stopped'].all() and not d['capped'].any()
    assert y[0].eq(0).all() and (y[1]-1).norm()<.1
