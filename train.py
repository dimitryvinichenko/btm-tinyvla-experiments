"""One CPU training process with explicit RNG streams and resumable checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from data import load,atomic_json,sha256
from methods import Policy,VisionEncoder,objective,target

def save(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

def initial_backbone(folder,manifest,stats):
    path=Path(folder)/'initial_backbone.pt'
    if not path.exists():
        torch.manual_seed(0);p=Policy(len(manifest['vocab']),stats,'fm')
        state={k:v for k,v in p.state_dict().items() if not k.startswith('vel.')}
        save(path,state)
    return path

def train(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    manifest,arr,frames,stats=load(args.data)
    init=initial_backbone(args.data,manifest,stats)
    run=Path(args.out);run.mkdir(parents=True,exist_ok=True)
    config=vars(args).copy();config.update(dataset_hash=manifest['dataset_hash'],initial_backbone_hash=sha256(init),
        source_hashes={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
        torch=torch.__version__,numpy=np.__version__,device='cpu',D=8,seed=0)
    if (run/'config.json').exists():assert json.loads((run/'config.json').read_text())==config,'configuration changed'
    atomic_json(run/'config.json',config)
    torch.manual_seed(0);p=Policy(len(manifest['vocab']),stats,args.method)
    result=p.load_state_dict(torch.load(init,weights_only=True),strict=False)
    assert set(result.missing_keys)=={k for k in p.state_dict() if k.startswith('vel.')}
    v=VisionEncoder(16,64);v.load_state_dict(torch.load(Path(args.data)/'initial_vision.pt',weights_only=True))
    opt=torch.optim.Adam(list(p.parameters())+list(v.parameters()),lr=.001)
    shuffle=torch.Generator().manual_seed(1);noise_rng=torch.Generator().manual_seed(2);time_rng=torch.Generator().manual_seed(3)
    ids=np.flatnonzero(arr['train']);perm=torch.empty(0,dtype=torch.long);offset=0;step=0;elapsed=0.
    checkpoint=run/'last.pt'
    if checkpoint.exists():
        z=torch.load(checkpoint,weights_only=False)
        assert z['config']==config
        p.load_state_dict(z['policy']);v.load_state_dict(z['vision']);opt.load_state_dict(z['optimizer'])
        step=z['step'];elapsed=z['elapsed_seconds'];perm=z['permutation'];offset=z['offset']
        for gen,key in [(shuffle,'shuffle'),(noise_rng,'noise'),(time_rng,'time')]:gen.set_state(z['rng'][key])
        torch.set_rng_state(z['torch_rng'])
    tensors={k:torch.from_numpy(arr[k]) for k in ['instruction_tokens','state','action','action_mask']}
    stat_t={k:torch.from_numpy(x) for k,x in stats.items()}
    params=dict(total=sum(x.numel() for x in p.parameters())+sum(x.numel() for x in v.parameters()),
                head=sum(x.numel() for x in p.vel.parameters()),cnn=sum(x.numel() for x in v.parameters()))
    atomic_json(run/'parameters.json',params)
    print('TRAIN',args.method,'power',args.power,'step',step,'to',args.steps,'train_samples',len(ids),'parameters',params,flush=True)
    start=time.perf_counter();base_elapsed=elapsed
    def snapshot():
        save(checkpoint,dict(config=config,step=step,policy=p.state_dict(),vision=v.state_dict(),optimizer=opt.state_dict(),
             permutation=perm,offset=offset,elapsed_seconds=base_elapsed+time.perf_counter()-start,
             rng={k:g.get_state() for k,g in [('shuffle',shuffle),('noise',noise_rng),('time',time_rng)]},torch_rng=torch.get_rng_state()))
    try:
        with (run/'train.jsonl').open('a',buffering=1) as log:
            while step<args.steps:
                if offset>=len(perm):perm=torch.randperm(len(ids),generator=shuffle);offset=0
                batch=ids[perm[offset:offset+args.batch_size].numpy()];offset+=len(batch)
                t=time.perf_counter();opt.zero_grad(set_to_none=True)
                images=torch.from_numpy(frames[batch].copy());feat=v(images)
                c=p.fuse(tensors['instruction_tokens'][batch],feat,tensors['state'][batch])
                clean=target(tensors['action'][batch],tensors['action_mask'][batch],stat_t)
                noise=torch.randn(clean.shape,generator=noise_rng);s=torch.rand(len(batch),generator=time_rng)
                loss,parts=objective(p,clean,c,noise,s,args.power,args.lam)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                loss.backward()
                if not all(q.grad is None or torch.isfinite(q.grad).all() for q in list(p.parameters())+list(v.parameters())):raise RuntimeError('nonfinite gradient')
                opt.step();step+=1
                row=dict(step=step,loss=float(loss.detach()),batch_size=len(batch),step_seconds=time.perf_counter()-t,
                    elapsed_seconds=base_elapsed+time.perf_counter()-start,**parts)
                log.write(json.dumps(row)+'\n')
                if step%100==0 or step==1:print(json.dumps(row),flush=True)
                if step%250==0 or step==args.steps:snapshot()
    except BaseException:
        snapshot();raise
    atomic_json(run/'completed.json',dict(step=step,elapsed_seconds=base_elapsed+time.perf_counter()-start,checkpoint_sha256=sha256(checkpoint)))
    print('COMPLETED',run,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--method',choices=['fm','btm-flow','btm-map'],required=True);ap.add_argument('--power',type=float,default=2)
    ap.add_argument('--lam',type=float,default=1);ap.add_argument('--steps',type=int,default=4000)
    ap.add_argument('--batch-size',type=int,default=128);ap.add_argument('--threads',type=int,default=4)
    train(ap.parse_args())
