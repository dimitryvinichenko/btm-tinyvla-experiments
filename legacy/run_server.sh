#!/bin/bash
set -euo pipefail
cd /experiment/project
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export PYTHONPATH=/experiment/python
export LD_LIBRARY_PATH=/experiment/mesa/usr/lib/x86_64-linux-gnu:/experiment/mesa/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export MPLCONFIGDIR=/experiment/cache/matplotlib
mkdir -p /experiment/cache/matplotlib
python -m pip install --no-index --no-deps --target /experiment/python /experiment/wheels/*.whl
python -m pytest test_methods.py -q -p no:cacheprovider
python data.py --out /experiment/data/smoke-v2 --episodes 2 --train-episodes 1
python train.py --data /experiment/data/smoke-v2 --out /experiment/runs/smoke-v2-fm --method fm --steps 10
python train.py --data /experiment/data/smoke-v2 --out /experiment/runs/smoke-v2-flow --method btm-flow --steps 10
python train.py --data /experiment/data/smoke-v2 --out /experiment/runs/smoke-v2-map --method btm-map --steps 10
python evaluate.py --run /experiment/runs/smoke-v2-fm --split val --episodes 1 --fm-steps 6
python evaluate.py --run /experiment/runs/smoke-v2-flow --split val --episodes 1 --max-nfe 24
python evaluate.py --run /experiment/runs/smoke-v2-map --split val --episodes 1
python data.py --out /experiment/data/fast --episodes 60 --train-episodes 48
for spec in 'fm-p2 fm 2' 'btm-flow-p2 btm-flow 2' 'fm-linear fm 1' 'btm-map-p2 btm-map 2'; do
    read -r name method power <<< "$spec"
    python train.py --data /experiment/data/fast --out /experiment/runs/"$name" --method "$method" --power "$power" --steps 4000
done
echo TRAINING_COMPLETE
