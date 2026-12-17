#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/artifacts/cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"
python -m pytest test_methods.py -q
mode="${1:-smoke}"
case "$mode" in
 smoke) episodes=2; train_episodes=1; steps=10; test_episodes=1; split=val ;;
 full) episodes=60; train_episodes=48; steps=4000; test_episodes=30; split=test ;;
 *) echo 'Usage: bash scripts/run_experiment.sh [smoke|full]' >&2; exit 2 ;;
esac
base="$PWD/artifacts/$mode"
python data.py --out "$base/data" --episodes "$episodes" --train-episodes "$train_episodes"
for spec in 'fm-p2 fm 2' 'btm-flow-p2 btm-flow 2' 'fm-linear fm 1' 'btm-map-p2 btm-map 2'; do
 read -r name method power <<< "$spec"
 python train.py --data "$base/data" --out "$base/runs/$name" --method "$method" --power "$power" --steps "$steps"
done
for name in fm-p2 fm-linear; do
 for k in 1 6; do
  python evaluate.py --run "$base/runs/$name" --split "$split" --episodes "$test_episodes" --fm-steps "$k"
 done
done
python evaluate.py --run "$base/runs/btm-flow-p2" --split "$split" --episodes "$test_episodes" --dt .02 --eps .02 --max-nfe 600
python evaluate.py --run "$base/runs/btm-map-p2" --split "$split" --episodes "$test_episodes" --map-iterations 1
if [[ "$mode" == full ]]; then
 BTM_EXPERIMENT_ROOT="$base" python analysis/finish.py
fi
