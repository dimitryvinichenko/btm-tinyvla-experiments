# TinyVLA: FM / BTM server experiment

This is the minimal implementation accompanying `../EXPERIMENT_PLAN.md`.
The original notebook and selected environment sources are in `vendor/`;
`sources.json` fixes upstream commits. The CNN/fusion definitions in
`seminar_core.py` are extracted from curator cells 44,45,48.

## Server isolation

- Code: `/home/d.vinichenko/btm-tinyvla-20261217/project`
- Data, checkpoints and logs: `/mnt/data/d.vinichenko/btm_tinyvla_20261217`
- Container: `d.vinichenko-btm-tinyvla-20261217`
- Existing image: `d.vinichenko/tm-03:dev`; no pulls, server downloads or GPUs.
- Limit: 4 CPUs, 8 GiB RAM, 256 PIDs; network disabled; read-only root/project.
- Offline wheels and Ubuntu Mesa libraries are prepared locally, verified and
  transferred. Mesa is extracted into the experiment folder, not installed on
  the host. Rendering uses OSMesa software, `LP_NUM_THREADS=2`.

`launch_server.sh` launches the finite sequence in `run_server.sh`: unit checks,
2+2 demonstration smoke, 10 updates per method, one rollout per task/method,
full 60+60 demonstrations, then four independent 4000-step runs:
FM-Power2, BTM-Autonomous-Power2, FM-linear, BTM-Map-Power2.

All heads use an eight-dimensional action target. PushT uses two physical
coordinates, ALOHA six; remaining coordinates have supervised zero targets.
FM head has 30,984 parameters; BTM head 31,088. Both learn the same initial
CNN/fusion independently. Map uses a zero-initialized final layer and residual
skip. Train seeds 0–47, offline validation seeds 48–59, separately per task.
Statistics use train episodes only. This is a controlled adaptation, not a
literal reproduction of the notebook's six-dimensional masked objective.

Adam lr=1e-3, batch128, no EMA, scheduler, clipping, AMP or pretrained weights.
Dataset and source hashes are in each run config. Checkpoints include optimizer,
independent RNG streams, permutation and position; saved every250 steps.

## Monitoring

```bash
docker inspect d.vinichenko-btm-tinyvla-20261217 --format '{{.State.Status}} {{.State.ExitCode}}'
tail -30 /mnt/data/d.vinichenko/btm_tinyvla_20261217/logs/pipeline-v2.log
docker stats --no-stream d.vinichenko-btm-tinyvla-20261217
```

An exit code0 with `TRAINING_COMPLETE` means training completed, not that final
evaluation is complete. Do not compare training loss magnitudes across methods.
An interrupted run can resume by running the same command/config and checkpoint;
configuration/source changes deliberately fail validation rather than reuse stale
metrics. No existing containers should be stopped to make room for this run.

## Evaluation (inside the same environment)

```bash
python evaluate.py --run /experiment/runs/fm-p2 --split test --episodes 30 --fm-steps 1
python evaluate.py --run /experiment/runs/fm-p2 --split test --episodes 30 --fm-steps 6
python evaluate.py --run /experiment/runs/btm-flow-p2 --split test --episodes 30 --max-nfe 600 --dt .02 --eps .02
python evaluate.py --run /experiment/runs/fm-linear --split test --episodes 30 --fm-steps 1
python evaluate.py --run /experiment/runs/fm-linear --split test --episodes 30 --fm-steps 6
python evaluate.py --run /experiment/runs/btm-map-p2 --split test --episodes 30 --map-iterations 1
```

Test resets10000–10029, validation resets20000 onward. Noise keyed by task,
episode and control step, independent of solver steps. Stopping parameters above
are fixed reference settings, not tuned on test results. Report capped fraction:
BTM is not guaranteed to reach an endpoint before600 evaluations. The module
writes per-episode JSONL, summary JSON, sample expert/generated actions, first
episode trajectories and GIFs. Validation action MSE uses one draw per held-out
observation and is not a conditional mode-coverage metric. Rollout latency includes
cold actions; use a separate warmed benchmark for publication latency claims.

GPU0/1 were occupied at initial inventory; GPU1 had a `DONT_USE_GPU1` process.
No device is exposed to this experiment. GPU2/3 are not assumed authorized merely
because they appeared idle.

Rendering imports are lazy: training never loads MuJoCo/OSMesa. This avoids an observed native OSMesa/Triton symbol conflict when Adam initializes in the existing server image. Core dumps are disabled per container; no host setting is changed.
