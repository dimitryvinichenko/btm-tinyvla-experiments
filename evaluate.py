"""Paired closed-loop evaluation; independent reset/noise keys; no test tuning."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from data import get_tasks,load,close_env,atomic_json,sha256
from methods import Policy,VisionEncoder,sample,target
from seminar_core import Tokenizer,_DIRECTIONS

def wilson(successes,n):
    z=1.959963985;p=successes/n;den=1+z*z/n;c=(p+z*z/(2*n))/den
    h=z/den*math.sqrt(p*(1-p)/n+z*z/(4*n*n));return [max(0,c-h),min(1,c+h)]

def load_policy(run, data=None):
    cfg=json.loads((run/'config.json').read_text())
    folder=Path(data) if data is not None else Path(cfg['data'])
    m,a,f,stats=load(folder)
    assert m['dataset_hash']==cfg['dataset_hash'], 'dataset differs from training'
    for name, expected in m['file_hashes'].items():
        assert sha256(folder/name)==expected, 'dataset file changed: '+name
    z=torch.load(run/'last.pt',weights_only=False)
    assert z['config']==cfg
    p=Policy(len(m['vocab']),stats,cfg['method']);p.load_state_dict(z['policy']);p.eval()
    v=VisionEncoder(16,64);v.load_state_dict(z['vision']);v.eval()
    return cfg,m,a,f,stats,p,v

def draw_noise(task,episode,step):
    # Stateless seed: independent of solver steps, early stopping and other episodes.
    g=torch.Generator().manual_seed(7_000_000+task*10**10+episode*1000+step)
    return torch.randn(1,8,generator=g)

@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    TASKS=get_tasks()
    run=Path(args.run);cfg,m,arr,frames,stats,p,v=load_policy(run,getattr(args,'data',None))
    sampler=dict(steps=args.fm_steps,dt=args.dt,eps=args.eps,max_nfe=args.max_nfe,map_iterations=args.map_iterations)
    label=(f'fm-k{args.fm_steps}' if p.method=='fm' else f'map-k{args.map_iterations}' if p.method=='btm-map' else f'flow-cap{args.max_nfe}-eps{args.eps}')
    out=Path(args.out) if getattr(args,'out',None) else run/f'eval-{args.split}-{label}'
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(checkpoint_sha256=sha256(run/'last.pt'),dataset_hash=cfg['dataset_hash'],split=args.split,
        episodes=args.episodes,sampler=sampler,threads=args.threads,device='cpu',torch=torch.__version__)
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
    atomic_json(out/'identity.json',identity)
    if (out/'summary.json').exists():print('Verified evaluation already exists',out,flush=True);return
    # Restart an incomplete evaluation without appending duplicate episodes.
    (out/'episodes.jsonl').write_text('')
    tokenizer=Tokenizer([t for task in TASKS for t in task['templates']]+_DIRECTIONS+['moving'])
    assert tokenizer.itos==m['vocab']
    mean=torch.from_numpy(stats['act_mean']);std=torch.from_numpy(stats['act_std'])
    rows=[];base=10000 if args.split=='test' else 20000
    started=time.perf_counter()
    for tid,task in enumerate(TASKS):
        env=task['env']()
        for episode in range(args.episodes):
            seed=base+episode;obs=env.reset(seed);done=False;ret=0.;step=0;lat=[];headlat=[];renderlat=[]
            nfes=[];cap=[];stop=[];aux=[];clip_coordinates=0;clip_vectors=0;trajectory=[];video=[]
            tokens=torch.from_numpy(tokenizer.encode(task['templates'][0])[None])
            while not done:
                t=time.perf_counter();frame=env.render_frame(96,96);renderlat.append(time.perf_counter()-t)
                t=time.perf_counter();feature=v(torch.from_numpy(frame[None]))
                cond=p.fuse(tokens,feature,torch.from_numpy(obs[None]))
                ht=time.perf_counter();y,diag=sample(p,cond,draw_noise(tid,seed,step),**sampler);headlat.append(time.perf_counter()-ht)
                raw=(y[0,:6]*std+mean)[:task['act_dim']].numpy()
                action=raw.clip(-1,1);lat.append(time.perf_counter()-t)
                clip_coordinates+=int((np.abs(raw)>1).sum());clip_vectors+=int((np.abs(raw)>1).any())
                nfes.append(int(diag['nfe'][0]));cap.append(bool(diag['capped'][0]));stop.append(bool(diag['stopped'][0]));aux.append(float(diag['aux_norm'][0]))
                if episode==0:
                    trajectory.append(dict(step=step,state=obs.tolist(),action=action.tolist(),raw_action=raw.tolist(),nfe=nfes[-1]))
                    if step%2==0:video.append(frame)
                obs,r,done,info=env.step(action);ret+=r;step+=1
            row=dict(task=task['name'],seed=seed,success=bool(info['success']),return_=ret,steps=step,
                final_position_error=float(info.get('pos_err',info.get('dist'))),
                final_orientation_error=float(info['ang_err']) if 'ang_err' in info else None,
                clip_coordinate_fraction=clip_coordinates/(step*task['act_dim']),clip_action_fraction=clip_vectors/step,
                nfe_mean=float(np.mean(nfes)),nfe_p95=float(np.quantile(nfes,.95)),
                capped_fraction=float(np.mean(cap)),stopped_fraction=float(np.mean(stop)),aux_norm_mean=float(np.mean(aux)),
                policy_latency_ms_mean=float(np.mean(lat)*1000),policy_latency_ms_p50=float(np.median(lat)*1000),
                policy_latency_ms_p95=float(np.quantile(lat,.95)*1000),head_latency_ms_mean=float(np.mean(headlat)*1000),
                render_latency_ms_mean=float(np.mean(renderlat)*1000))
            rows.append(row)
            with (out/'episodes.jsonl').open('a') as log:log.write(json.dumps(row)+'\n')
            if episode==0:
                atomic_json(out/f'{task["name"]}-trajectory.json',trajectory)
                # GIF is local and avoids external video dependencies.
                from PIL import Image
                images=[Image.fromarray(x) for x in video]
                if images:images[0].save(out/f'{task["name"]}.gif',save_all=True,append_images=images[1:],duration=200,loop=0)
            print('EVAL',label,json.dumps(row),flush=True)
        close_env(env)
    # Marginal/conditional diagnostics on validation only: one target per observation.
    ids=np.concatenate([np.flatnonzero((~arr['train'])&(arr['task_id']==i))[:64] for i in range(2)]);stat_t={k:torch.from_numpy(x) for k,x in stats.items()}
    c=p.fuse(torch.from_numpy(arr['instruction_tokens'][ids]),v(torch.from_numpy(frames[ids].copy())),torch.from_numpy(arr['state'][ids]))
    clean=target(torch.from_numpy(arr['action'][ids]),torch.from_numpy(arr['action_mask'][ids]),stat_t)
    generated,_=sample(p,c,torch.randn((len(ids),8),generator=torch.Generator().manual_seed(90001)),**sampler)
    mask=torch.from_numpy(arr['action_mask'][ids]);mse=(((generated[:,:6]-clean[:,:6]).square()*mask).sum(1)/mask.sum(1)).mean().item()
    np.savez(out/'validation_action_samples.npz',generated=generated.numpy(),expert=clean.numpy(),task_id=arr['task_id'][ids],mask=mask.numpy())
    summary=dict(identity=identity,validation_single_draw_normalized_mse=mse,evaluation_seconds=time.perf_counter()-started,tasks={})
    for task in TASKS:
        r=[x for x in rows if x['task']==task['name']];successes=sum(x['success'] for x in r)
        values={k:float(np.mean([x[k] for x in r])) for k in ['return_','steps','final_position_error',
          'clip_coordinate_fraction','clip_action_fraction','nfe_mean','capped_fraction','stopped_fraction','aux_norm_mean',
          'policy_latency_ms_mean','head_latency_ms_mean','render_latency_ms_mean']}
        if task['name']=='pusht':values['final_orientation_error']=float(np.mean([x['final_orientation_error'] for x in r]))
        summary['tasks'][task['name']]=dict(episodes=len(r),successes=successes,success_rate=successes/len(r),success_ci=wilson(successes,len(r)),**values)
    atomic_json(out/'summary.json',summary);print('EVAL COMPLETED',out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',help='Relocated dataset; hashes must match checkpoint');ap.add_argument('--out',help='Separate evaluation output directory');ap.add_argument('--run',required=True);ap.add_argument('--split',choices=['val','test'],required=True)
    ap.add_argument('--episodes',type=int,default=30);ap.add_argument('--fm-steps',type=int,default=6)
    ap.add_argument('--max-nfe',type=int,default=600);ap.add_argument('--eps',type=float,default=.02)
    ap.add_argument('--dt',type=float,default=.02);ap.add_argument('--map-iterations',type=int,default=1)
    ap.add_argument('--threads',type=int,default=4);evaluate(ap.parse_args())
