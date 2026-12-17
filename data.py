"""Curator demonstration recipe, with episode provenance and train-only stats."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'osmesa')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'vendor/zero2robot'))
import numpy as np
import torch
from seminar_core import VisionEncoder, Tokenizer, _DIRECTIONS

def get_tasks():
    from curriculum.common.envs.pusht.pusht_env import PushTEnv
    from curriculum.common.envs.pusht.scripted_expert import ScriptedExpert as PushtExpert
    from curriculum.common.envs.aloha_cube.aloha_cube_env import AlohaCubeEnv
    from curriculum.common.envs.aloha_cube.scripted_expert import ScriptedExpert as AlohaExpert
    return [
     dict(name='pusht', env=PushTEnv, expert=PushtExpert, act_dim=2, templates=[
      'push the t block onto the target', 'slide the tee onto the goal',
      'move the t shape to the target pose', 'push the block until it covers the target']),
     dict(name='aloha', env=AlohaCubeEnv, expert=AlohaExpert, act_dim=6, templates=[
      'transfer the cube to the other arm', 'hand the cube from the right arm to the left arm',
      'pick up the cube and pass it to the left gripper',
      'carry the cube across and place it on the target'])]


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path, value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); tmp.replace(path)

def close_env(env):
    if env._renderer is not None: env._renderer.close()

def prepare(folder, episodes=60, train_episodes=48):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    manifest_path=folder/'manifest.json'
    code_hash=sha256(__file__)
    if manifest_path.exists():
        m=json.loads(manifest_path.read_text())
        assert (m['episodes_per_task'],m['train_episodes'],m['data_code_hash']) == (episodes,train_episodes,code_hash)
        for name,digest in m['file_hashes'].items(): assert sha256(folder/name)==digest,name
        print('Reusing verified dataset',folder,flush=True);return
    import mujoco
    TASKS=get_tasks()
    begin=time.perf_counter();torch.manual_seed(0)
    encoder=VisionEncoder(16,64).eval().requires_grad_(False)
    tokenizer=Tokenizer([t for task in TASKS for t in task['templates']]+_DIRECTIONS+['moving'])
    rows={k:[] for k in ['state','action','action_mask','instruction_tokens','task_id',
                          'episode_id','episode_seed','step_index','train']}
    frames=[];episode_log=[]
    for tid,task in enumerate(TASKS):
        env=task['env']()
        for e in range(episodes):
            obs=env.reset(e);expert=task['expert'](noise=0.,seed=e);done=False;step=0
            while not done:
                action=expert.action(env)
                if step%2==0:
                    a=np.zeros(6,np.float32);a[:task['act_dim']]=action
                    mask=np.zeros(6,np.float32);mask[:task['act_dim']]=1
                    instruction=task['templates'][(tid*7919+e)%4]
                    for k,v in dict(state=obs.astype(np.float32),action=a,action_mask=mask,
                        instruction_tokens=tokenizer.encode(instruction),task_id=tid,
                        episode_id=e,episode_seed=e,step_index=step,train=e<train_episodes).items():rows[k].append(v)
                    frames.append(env.render_frame(96,96))
                obs,_,done,info=env.step(action);step+=1
            episode_log.append(dict(task=task['name'],episode_id=e,seed=e,steps=step,success=bool(info['success'])))
        close_env(env)
        print('Collected',task['name'],episodes,'episodes',flush=True)
    arrays={k:np.asarray(v) for k,v in rows.items()};frames=np.asarray(frames,np.uint8)
    features=[]
    with torch.no_grad():
        for i in range(0,len(frames),128):features.append(encoder(torch.from_numpy(frames[i:i+128])).numpy())
    features=np.concatenate(features);train=arrays['train'];actions=arrays['action'];mask=arrays['action_mask'].astype(bool)
    mean=np.asarray([actions[train & mask[:,j],j].mean() if (train&mask[:,j]).any() else 0 for j in range(6)],np.float32)
    std=np.asarray([actions[train & mask[:,j],j].std() if (train&mask[:,j]).any() else 1 for j in range(6)],np.float32)
    std=np.where(std<1e-4,1.,std).astype(np.float32)
    states=arrays['state'][train];feats=features[train]
    stats=dict(act_mean=mean,act_std=std,state_min=states.min(0).astype(np.float32),
        state_range=np.maximum(states.max(0)-states.min(0),0).astype(np.float32),
        feat_mean=feats.mean(0).astype(np.float32),feat_std=feats.std(0).astype(np.float32))
    for k in ['state_range','feat_std']:stats[k]=np.where(stats[k]<1e-4,1.,stats[k]).astype(np.float32)
    np.save(folder/'frames.npy',frames)
    np.savez(folder/'dataset.npz',**arrays,image_features=features)
    np.savez(folder/'stats.npz',**stats)
    torch.save(encoder.state_dict(),folder/'initial_vision.pt')
    files=['frames.npy','dataset.npz','stats.npz','initial_vision.pt']
    hashes={n:sha256(folder/n) for n in files}
    m=dict(seed=0,episodes_per_task=episodes,train_episodes=train_episodes,stride=2,
        vocab=tokenizer.itos,source_commits=json.loads((ROOT/'sources.json').read_text()),
        mujoco=mujoco.__version__,numpy=np.__version__,data_code_hash=code_hash,
        file_hashes=hashes,dataset_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        sample_counts={task['name']:{split:int(((arrays['task_id']==i)&(train if split=='train' else ~train)).sum())
          for split in ['train','val']} for i,task in enumerate(TASKS)},
        episodes=episode_log,seconds=time.perf_counter()-begin)
    atomic_json(manifest_path,m);print(json.dumps({k:m[k] for k in ['dataset_hash','sample_counts','seconds']},indent=2),flush=True)

def load(folder):
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text())
    with np.load(folder/'dataset.npz') as z:arrays={k:z[k] for k in z.files}
    with np.load(folder/'stats.npz') as z:stats={k:z[k] for k in z.files}
    return m,arrays,np.load(folder/'frames.npy',mmap_mode='r'),stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=60)
    p.add_argument('--train-episodes',type=int,default=48);a=p.parse_args()
    torch.set_num_threads(4);prepare(a.out,a.episodes,a.train_episodes)
