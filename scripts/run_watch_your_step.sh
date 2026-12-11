#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
unset DISPLAY CUDA_VISIBLE_DEVICES
out=logs/watch_your_step/run
mkdir -p "$out"
exec "${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}" -u scripts/train_watch_your_step.py "$@" >>"$out/train.log" 2>&1
