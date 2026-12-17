#!/bin/bash
# Run on santafe as d.vinichenko. No image pulls, downloads, GPU, or host packages.
set -euo pipefail
code=/home/d.vinichenko/btm-tinyvla-20261217
experiment=/mnt/data/d.vinichenko/btm_tinyvla_20261217
cd "$code"
mkdir -p "$experiment/mesa" "$experiment/logs"
for deb in "$code"/debs/*.deb; do dpkg-deb -x "$deb" "$experiment/mesa"; done
cd "$experiment/mesa/usr/lib/x86_64-linux-gnu"
if test ! -e libOSMesa.so; then ln -s libOSMesa.so.8 libOSMesa.so; fi
docker run -d --name d.vinichenko-btm-tinyvla-20261217 \
  --pull never --network none --cpus 4 --memory 8g --memory-swap 8g \
  --pids-limit 256 --ulimit core=0 --shm-size 512m --read-only --tmpfs /tmp:rw,size=1g \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
  -e PYTHONFAULTHANDLER=1 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void \
  -v "$experiment":/experiment \
  -v "$code/project":/experiment/project:ro \
  -v "$code/wheels":/experiment/wheels:ro \
  --entrypoint bash d.vinichenko/tm-03:dev \
  -c 'bash /experiment/project/run_server.sh > /experiment/logs/pipeline-v2.log 2>&1'
