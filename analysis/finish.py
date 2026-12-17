"""Final paired evaluations, warmed CPU timing and plots; no model/data changes."""
import csv
import json
import os
from pathlib import Path
import resource
import tarfile
import importlib.metadata
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
import numpy as np
import torch
from data import atomic_json
from evaluate import load_policy,draw_noise
from methods import sample

ROOT=Path(os.environ.get('BTM_EXPERIMENT_ROOT', '/experiment'));RUNS=ROOT/'runs';OUT=ROOT/'results';
SPECS=[('fm-p2',{'fm_steps':1}),('fm-p2',{'fm_steps':6}),
       ('btm-flow-p2',{'max_nfe':600}),('fm-linear',{'fm_steps':1}),
       ('fm-linear',{'fm_steps':6}),('btm-map-p2',{'map_iterations':1})]

def warmed_benchmark(run,opts,data=None):
    cfg,m,a,frames,stats,p,v=load_policy(run,data)
    ids=np.concatenate([np.flatnonzero((~a['train'])&(a['task_id']==i))[:64] for i in [0,1]])
    settings=dict(steps=opts.get('fm_steps',6),dt=opts.get('dt',.02),eps=opts.get('eps',.02),max_nfe=opts.get('max_nfe',600),map_iterations=opts.get('map_iterations',1))
    head_times=[];policy_times=[];nfe=[]
    with torch.no_grad():
        for k in range(250):
            i=int(ids[k%len(ids)]);image=torch.from_numpy(frames[i:i+1].copy())
            tokens=torch.from_numpy(a['instruction_tokens'][i:i+1]);state=torch.from_numpy(a['state'][i:i+1])
            noise=draw_noise(int(a['task_id'][i]),31000+i,k)
            c=p.fuse(tokens,v(image),state)
            t=time.perf_counter_ns();_,d=sample(p,c,noise,**settings);h=(time.perf_counter_ns()-t)/1e6
            t=time.perf_counter_ns();c2=p.fuse(tokens,v(image),state);y,_=sample(p,c2,noise,**settings)
            raw=y[0,:6]*torch.from_numpy(stats['act_std'])+torch.from_numpy(stats['act_mean'])
            raw[:2 if a['task_id'][i]==0 else 6].clamp(-1,1).numpy()
            total=(time.perf_counter_ns()-t)/1e6
            if k>=50:head_times.append(h);policy_times.append(total);nfe.append(int(d['nfe'][0]))
    def summary(x):return dict(mean=float(np.mean(x)),p50=float(np.median(x)),p95=float(np.quantile(x,.95)))
    return dict(device='cpu',batch_size=1,threads=4,warmup=50,repeats=200,
                head_ms=summary(head_times),policy_ms=summary(policy_times),nfe=summary(nfe),sampler=settings)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    rows=[];benches={};finished=set()
    for mandatory in ['fm-p2','btm-flow-p2']:
        assert (RUNS/mandatory/'completed.json').exists(),mandatory
    for name,opts in SPECS:
        run=RUNS/name
        if not (run/'completed.json').exists():
            print('SKIPPED incomplete optional run',name,flush=True);continue
        assert json.loads((run/'completed.json').read_text())['step']==4000
        finished.add(name)
        cmd=[sys.executable,str(PROJECT/'evaluate.py'),'--run',str(run),'--split','test','--episodes','30']
        for key,value in opts.items():cmd += ['--'+key.replace('_','-'),str(value)]
        subprocess.run(cmd,check=True)
        label=('fm-k'+str(opts['fm_steps']) if 'fm_steps' in opts else 'map-k1' if name=='btm-map-p2' else 'flow-cap600-eps0.02')
        evaluation=run/f'eval-test-{label}'
        result=json.loads((evaluation/'summary.json').read_text())
        benchpath=evaluation/'warmed_benchmark.json'
        if benchpath.exists():bench=json.loads(benchpath.read_text())
        else:bench=warmed_benchmark(run,opts);atomic_json(benchpath,bench)
        train=json.loads((run/'completed.json').read_text());params=json.loads((run/'parameters.json').read_text())
        for task,m in result['tasks'].items():
            rows.append(dict(method=name+'/'+label,task=task,success_rate=m['success_rate'],
              ci_lo=m['success_ci'][0],ci_hi=m['success_ci'][1],mean_return=m['return_'],
              final_position_error=m['final_position_error'],final_orientation_error=m.get('final_orientation_error',''),
              episode_steps=m['steps'],nfe_mean=m['nfe_mean'],capped_fraction=m['capped_fraction'],
              clipping_fraction=m['clip_coordinate_fraction'],head_latency_ms=bench['head_ms']['p50'],
              policy_latency_ms=bench['policy_ms']['p50'],policy_latency_p95_ms=bench['policy_ms']['p95'],
              training_seconds=train['elapsed_seconds'],parameters=params['total']))
        atomic_json(OUT/'partial_summary.json',rows)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,task in zip(axes,['pusht','aloha']):
        for r in rows:
            if r['task']!=task:continue
            ax.errorbar(r['policy_latency_ms'],r['success_rate'],
              yerr=[[max(0.,r['success_rate']-r['ci_lo'])],[max(0.,r['ci_hi']-r['success_rate'])]],fmt='o',label=r['method'],capsize=3)
        ax.set(title=task,xlabel='Warmed policy latency, ms (CPU, batch 1)',ylabel='Success rate',ylim=(-.05,1.05))
        ax.grid(alpha=.3);ax.legend(fontsize=7)
    fig.savefig(OUT/'quality_latency.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,name in zip(axes.flat,['fm-p2','btm-flow-p2','fm-linear','btm-map-p2']):
        if name not in finished:
            ax.set_title(name+' (not completed)');ax.axis('off');continue
        history=[json.loads(line) for line in (RUNS/name/'train.jsonl').read_text().splitlines()]
        for key in (['transport','boundary'] if name=='btm-map-p2' else ['loss']):
            y=np.asarray([h[key] for h in history]);width=min(100,len(y))
            ax.plot([h['step'] for h in history][width-1:],np.convolve(y,np.ones(width)/width,mode='valid'),label=key)
        ax.set(title=name,xlabel='Optimizer steps',ylabel='Own training objective');ax.legend();ax.grid(alpha=.3)
    fig.savefig(OUT/'training_curves.png',dpi=180);plt.close(fig)
    text=['# Preliminary server experiment','',
      'One training seed; 30 fixed test reset states per task. Wilson intervals describe episodes, not training variability.',
      'All arms use supervised D=8 targets and a shared initial CNN/fusion. FM-P2 vs BTM-flow-P2 is the matched-clock comparison.',
      'Stopping eps=.02, dt=.02, max NFE600 was fixed before test; capped fraction must accompany BTM scores.',
      'No conditional mode-coverage claim is supported by this dataset.','',
      '| Method | Task | NFE | Success | Mean return | Policy p50 ms | Train min | Cap fraction |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:text.append(f'| {r["method"]} | {r["task"]} | {r["nfe_mean"]:.1f} | {r["success_rate"]:.3f} | {r["mean_return"]:.2f} | {r["policy_latency_ms"]:.3f} | {r["training_seconds"]/60:.1f} | {r["capped_fraction"]:.3f} |')
    text+=['','RSS peak of analysis process, KiB: '+str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    packages={n:importlib.metadata.version(n) for n in ['torch','numpy','scipy','matplotlib','mujoco','PyOpenGL','glfw','Pillow']}
    atomic_json(OUT/'runtime_packages.json',dict(python=sys.version,packages=packages,device='cpu',threads=4))
    delivery=ROOT/'BTM_TINYVLA_RESULTS.tar.gz'
    with tarfile.open(delivery,'w:gz') as archive:
        archive.add(ROOT/'data/fast' if (ROOT/'data/fast').exists() else ROOT/'data',arcname='data/fast')
        for name in sorted(finished):archive.add(RUNS/name,arcname='runs/'+name)
        archive.add(OUT,arcname='results')
        archive.add(PROJECT,arcname='project',filter=lambda item:None if set(Path(item.name).parts) & {'__pycache__', '.git', '.venv', 'artifacts', '.pytest_cache'} else item)
    atomic_json(OUT/'completed.json',dict(rows=len(rows),archive=str(delivery),archive_bytes=delivery.stat().st_size,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('FINAL EVALUATION COMPLETE',flush=True)

if __name__=='__main__':main()
