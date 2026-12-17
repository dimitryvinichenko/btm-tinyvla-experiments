#!/bin/bash
# Only waits for this experiment's container, then starts its finite evaluation.
set -euo pipefail
code=/home/d.vinichenko/btm-tinyvla-20261217
experiment=/mnt/data/d.vinichenko/btm_tinyvla_20261217
exitcode=$(docker wait d.vinichenko-btm-tinyvla-20261217)
if test "$exitcode" != 0; then echo "Training pipeline exited $exitcode; checking completed primary runs"; fi
for name in fm-p2 btm-flow-p2; do
  test -f "$experiment/runs/$name/completed.json"
done
docker run -d --name d.vinichenko-btm-evaluation-20261217 \
  --pull never --network none --cpus 4 --memory 8g --memory-swap 8g \
  --pids-limit 256 --ulimit core=0 --shm-size 512m --read-only --tmpfs /tmp:rw,size=1g \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
  -e PYTHONFAULTHANDLER=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=4 \
  -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e LIBGL_ALWAYS_SOFTWARE=1 -e LP_NUM_THREADS=2 \
  -e PYTHONPATH=/experiment/python \
  -e LD_LIBRARY_PATH=/experiment/mesa/usr/lib/x86_64-linux-gnu:/experiment/mesa/lib/x86_64-linux-gnu \
  -e MPLCONFIGDIR=/experiment/cache/matplotlib \
  -v "$experiment":/experiment -v "$code/project":/experiment/project:ro \
  --entrypoint bash d.vinichenko/tm-03:dev \
  -c 'cd /experiment/project; mkdir -p /experiment/results; python analysis/finish.py > /experiment/results/evaluation.log 2>&1'
