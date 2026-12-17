"""Result-oriented entry point. Table regeneration needs only Python's stdlib."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

PROJECT = Path(__file__).resolve().parent
CONFIG = json.loads((PROJECT / 'experiments/defense.json').read_text())
ARCHIVE_SHA256 = (PROJECT / 'results/ARCHIVE_SHA256.txt').read_text().split()[0]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def variants(name):
    return CONFIG['variants'].items() if name == 'all' else [(name, CONFIG['variants'][name])]


def wilson(k, n):
    z = 1.959963985
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z/denominator * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0, center-half), min(1, center+half)


def collect(root=None):
    """Recompute success and NFE from episodes, never from a saved summary table."""
    run_root = root / 'runs' if root else PROJECT / 'results/raw/runs'
    rows = []
    for key, spec in CONFIG['variants'].items():
        run = run_root / spec['model']
        evaluation = root / 'evaluations' / key if root else run / ('eval-test-' + spec['label'])
        identity = read(evaluation / 'identity.json')
        records = [json.loads(line) for line in (evaluation / 'episodes.jsonl').read_text().splitlines()]
        bench = read(evaluation / 'warmed_benchmark.json')
        if root and bench.get('checkpoint_sha256') != identity['checkpoint_sha256']:
            raise ValueError(f'Benchmark and evaluation checkpoints differ: {key}')
        if root and bench.get('sampler') != identity['sampler']:
            raise ValueError(f'Benchmark and evaluation samplers differ: {key}')
        for task in ['pusht', 'aloha']:
            episodes = [e for e in records if e['task'] == task]
            expected_seeds = set(range(10000 if identity['split'] == 'test' else 20000,
                                       (10000 if identity['split'] == 'test' else 20000) + identity['episodes']))
            if len(episodes) != identity['episodes'] or {e['seed'] for e in episodes} != expected_seeds:
                raise ValueError(f'Incomplete or duplicate episodes: {evaluation}, {task}')
            successes = sum(e['success'] for e in episodes)
            lo, hi = wilson(successes, len(episodes))
            rows.append(dict(variant=key, method=spec['model']+'/'+spec['label'], task=task,
                             successes=successes, episodes=len(episodes), success_rate=successes/len(episodes),
                             ci_lo=lo, ci_hi=hi,
                             nfe_mean=sum(e['nfe_mean'] for e in episodes)/len(episodes),
                             capped_fraction=sum(e['capped_fraction'] for e in episodes)/len(episodes),
                             policy_latency_ms=bench['policy_ms']['p50'],
                             policy_latency_p95_ms=bench['policy_ms']['p95']))
    return rows, run_root


def table(root, out):
    rows, _ = collect(root)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'metrics.json', rows)
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Slide 3: quality versus generation cost', '',
             'Source: '+('fresh evaluations in '+str(root) if root else 'committed reference episode logs and CPU benchmarks'),
             'Success/NFE recomputed from episodes; CPU p50 read from warmed_benchmark.json.',
             'Latency is one joint benchmark over validation observations from both tasks.', '',
             '| Model | NFE PushT / ALOHA | PushT | ALOHA | CPU p50, ms |',
             '|---|---:|---:|---:|---:|']
    for key, spec in CONFIG['variants'].items():
        p, a = [r for r in rows if r['variant'] == key]
        lines.append(f'| {spec["title"]} | {p["nfe_mean"]:.1f} / {a["nfe_mean"]:.1f} | '
                     f'{100*p["success_rate"]:.1f}% ({p["successes"]}/{p["episodes"]}) | '
                     f'{100*a["success_rate"]:.1f}% ({a["successes"]}/{a["episodes"]}) | {p["policy_latency_ms"]:.2f} |')
    (out / 'slide3.md').write_text('\n'.join(lines)+'\n')
    write(out / 'provenance.json', dict(config=CONFIG, config_sha256=digest(PROJECT/'experiments/defense.json'),
                                      source=str(root) if root else 'results/raw/runs',
                                      mode='new evaluation' if root else 'reference artifact regeneration'))
    print(out / 'slide3.md')


def figures(root, out):
    os.environ.setdefault('MPLCONFIGDIR', str(PROJECT/'artifacts/cache/matplotlib'))
    os.environ.setdefault('XDG_CACHE_HOME', str(PROJECT/'artifacts/cache'))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    rows, run_root = collect(root)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for ax, task in zip(axes, ['pusht', 'aloha']):
        for r in rows:
            if r['task'] == task:
                ax.errorbar(r['policy_latency_ms'], r['success_rate'],
                            yerr=[[max(0, r['success_rate']-r['ci_lo'])],
                                  [max(0, r['ci_hi']-r['success_rate'])]],
                            fmt='o', label=r['method'], capsize=3)
        ax.set(title=task, xlabel='Warmed policy latency, ms (CPU, batch 1)',
               ylabel='Success rate', ylim=(-.05, 1.05))
        ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.savefig(out/'quality_latency.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for ax, name in zip(axes.flat, CONFIG['models']):
        history = [json.loads(line) for line in (run_root/name/'train.jsonl').read_text().splitlines()]
        width = min(100, len(history))
        for key in ['transport', 'boundary'] if name == 'btm-map-p2' else ['loss']:
            ax.plot([h['step'] for h in history][width-1:],
                    np.convolve([h[key] for h in history], np.ones(width)/width, mode='valid'), label=key)
        ax.set(title=name, xlabel='Optimizer steps', ylabel='Own training objective')
        ax.legend(); ax.grid(alpha=.3)
    fig.savefig(out/'training_curves.png', dpi=180); plt.close(fig)
    print(out)


def restore(archive, root):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('Archive SHA-256 differs from the reference; nothing extracted')
    if root.exists() and any(root.iterdir()):
        raise ValueError('Restore destination must be empty; choose a new --root')
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as t:
        for member in t.getmembers():
            relative = Path(member.name)
            if not relative.parts or relative.parts[0] not in {'data', 'runs'}:
                continue
            if relative.is_absolute() or '..' in relative.parts or not (member.isdir() or member.isfile()):
                raise ValueError('Unsupported archive member: '+member.name)
            destination = root/relative
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(member) as source, destination.open('wb') as target:
                    shutil.copyfileobj(source, target)
    write(root/'restored.json', dict(archive_sha256=ARCHIVE_SHA256))
    print('Restored data and checkpoints to', root)


def command(script, options):
    argv = [sys.executable, str(PROJECT/script)]
    for key, value in options.items():
        argv.extend(['--'+key.replace('_', '-'), str(value)])
    print('+', ' '.join(argv), flush=True)
    env = os.environ.copy()
    env.setdefault('OMP_NUM_THREADS', '4')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '4')
    env.setdefault('MUJOCO_GL', 'osmesa')
    env.setdefault('PYOPENGL_PLATFORM', 'osmesa')
    env.setdefault('MPLCONFIGDIR', str(PROJECT/'artifacts/cache/matplotlib'))
    subprocess.run(argv, cwd=PROJECT, env=env, check=True)


def generate(root, smoke=False):
    command('data.py', dict(out=root/'data/fast', **(dict(episodes=2, train_episodes=1) if smoke else CONFIG['data'])))


def train(root, model, smoke=False):
    names = CONFIG['models'] if model == 'all' else [model]
    for name in names:
        settings = dict(CONFIG['training'])
        if smoke: settings['steps'] = 10
        command('train.py', dict(data=root/'data/fast', out=root/'runs'/name, **CONFIG['models'][name], **settings))


def evaluate(root, variant, smoke=False):
    for key, spec in variants(variant):
        settings = dict(CONFIG['evaluation'])
        if smoke: settings.update(episodes=1, split='val', max_nfe=24)
        for option in ['fm_steps', 'map_iterations']:
            if option in spec: settings[option] = spec[option]
        command('evaluate.py', dict(run=root/'runs'/spec['model'], data=root/'data/fast',
                                    out=root/'evaluations'/key, **settings))


def benchmark(root, variant):
    # Keep torch and the simulation stack optional for artifact regeneration.
    import torch
    from analysis.finish import warmed_benchmark
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    for key, spec in variants(variant):
        options = {k: spec[k] for k in ['fm_steps', 'map_iterations'] if k in spec}
        options.update({k: CONFIG['evaluation'][k] for k in ['max_nfe', 'dt', 'eps']})
        result = warmed_benchmark(root/'runs'/spec['model'], options, data=root/'data/fast')
        result['checkpoint_sha256'] = digest(root/'runs'/spec['model']/'last.pt')
        write(root/'evaluations'/key/'warmed_benchmark.json', result)
        print(key, result['policy_ms'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    for name in ['table', 'figures']:
        p = sub.add_parser(name, help='Regenerate result from stored episodes/logs; no model execution')
        p.add_argument('--root', type=Path, help='Use fresh evaluations under ROOT/evaluations instead of reference')
        p.add_argument('--out', type=Path, default=PROJECT/'artifacts/reproduced')
    p = sub.add_parser('restore', help='Verify and unpack reference data/checkpoints')
    p.add_argument('--archive', type=Path, default=PROJECT/'assets/reference-results.tar.gz')
    p.add_argument('--root', type=Path, default=PROJECT/'artifacts/reference')
    for name in ['data', 'train', 'evaluate', 'benchmark', 'run']:
        p = sub.add_parser(name)
        p.add_argument('--root', type=Path, default=PROJECT/'artifacts/full')
        if name == 'train': p.add_argument('--model', choices=['all', *CONFIG['models']], default='all')
        if name in ['evaluate', 'benchmark', 'run']:
            p.add_argument('--variant', choices=['all', *CONFIG['variants']], default='all')
        if name == 'run': p.add_argument('--smoke', action='store_true', help='10 updates, val episode, flow cap=24; not paper results')
    args = ap.parse_args()
    if args.root: args.root = args.root.resolve()
    if args.action == 'table': table(args.root, args.out)
    elif args.action == 'figures': figures(args.root, args.out)
    elif args.action == 'restore': restore(args.archive, args.root)
    elif args.action == 'data': generate(args.root)
    elif args.action == 'train': train(args.root, args.model)
    elif args.action == 'evaluate': evaluate(args.root, args.variant)
    elif args.action == 'benchmark': benchmark(args.root, args.variant)
    elif args.action == 'run':
        if args.smoke and args.root == (PROJECT/'artifacts/full').resolve():
            ap.error('Use --root artifacts/smoke with --smoke to keep smoke outputs separate')
        generate(args.root, args.smoke)
        models = dict.fromkeys(spec['model'] for _, spec in variants(args.variant))
        for model in models: train(args.root, model, args.smoke)
        evaluate(args.root, args.variant, args.smoke)
        if not args.smoke:
            # Run the benchmark in a fresh process, so thread settings are applied once.
            subprocess.run([sys.executable, str(PROJECT/'reproduce.py'), 'benchmark', '--root', str(args.root),
                            '--variant', args.variant], check=True)
            if args.variant == 'all':
                table(args.root, args.root/'results'); figures(args.root, args.root/'results')
        print('Completed:', args.root)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
