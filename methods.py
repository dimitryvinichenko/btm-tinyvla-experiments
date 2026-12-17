"""Matched conditional heads and BTM objectives (official package reused)."""
from pathlib import Path
import sys
import torch
from torch import nn
from seminar_core import TinyVLA, VisionEncoder, sinusoidal_embed
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor/btm'))
from btm.interpolants import Power, interpolate

D=8

class Policy(TinyVLA):
    def __init__(self,vocab_size,stats,method):
        super().__init__(vocab_size,64,64,2,4,128,stats)
        self.method=method
        w=128 if method=='fm' else 140
        inp=D+64+(32 if method=='fm' else 0)
        self.vel=nn.Sequential(nn.Linear(inp,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,D))
        if method=='btm-map':
            nn.init.zeros_(self.vel[-1].weight);nn.init.zeros_(self.vel[-1].bias)

    def head(self,x,c,s=None):
        inputs=[x]
        if self.method=='fm':inputs.append(sinusoidal_embed(s*1000.,32))
        inputs.append(c);out=self.vel(torch.cat(inputs,1))
        return x+out if self.method=='btm-map' else out

def target(actions,mask,stats):
    normalized=(actions-stats['act_mean'])/stats['act_std']
    return torch.cat([normalized*mask,torch.zeros(len(actions),2,device=actions.device)],1)

def objective(policy,clean,cond,noise,s,power=2.,lam=1.):
    I,dI=interpolate(Power(power),noise,clean,s[:,None])
    if policy.method!='btm-map':
        pred=policy.head(I,cond,s)
        loss=(pred-dI).square().mean()
        return loss,{'regression':float(loss.detach())}
    out=policy.head(I,cond)
    with torch.no_grad():
        _,q=torch.func.jvp(lambda x:policy.head(x,cond.detach()),(I,),(dI,))
        stopped=out.detach()+q
    transport=(out-stopped).square().mean()
    boundary=(policy.head(clean,cond)-clean).square().mean()
    return transport+lam*boundary,{'transport':float(transport.detach()),'boundary':float(boundary.detach())}

@torch.no_grad()
def sample(policy,c,noise,steps=6,dt=.02,eps=.02,max_nfe=600,map_iterations=1):
    x=noise.clone();B=len(x);nfe=torch.zeros(B,dtype=torch.long,device=x.device)
    stopped=torch.zeros(B,dtype=torch.bool,device=x.device)
    if policy.method=='fm':
        for k in range(steps):x+=policy.head(x,c,torch.full((B,),k/steps,device=x.device))/steps
        nfe.fill_(steps)
    elif policy.method=='btm-map':
        for _ in range(map_iterations):x=policy.head(x,c)
        nfe.fill_(map_iterations)
    else:
        for _ in range(max_nfe):
            active=~stopped
            if not active.any():break
            ids=active.nonzero(as_tuple=True)[0];v=policy.head(x[ids],c[ids]);nfe[ids]+=1
            small=v.norm(dim=1)<eps;stopped[ids[small]]=True
            move=ids[~small];x[move]+=dt*v[~small]
    return x,dict(nfe=nfe,stopped=stopped,capped=(~stopped if policy.method=='btm-flow' else torch.zeros_like(stopped)),aux_norm=x[:,6:].norm(dim=1))
