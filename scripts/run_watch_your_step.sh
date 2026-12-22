#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
unset DISPLAY CUDA_VISIBLE_DEVICES
out=logs/watch_your_step/run
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ ${args[i]} == --ppo-from || ${args[i]} == --ppo-from=* ]]; then out=logs/watch_your_step/ppo_reward_v2_from100; fi
done
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[i]}" in
    --device) MUJOCO_EGL_DEVICE_ID="${args[i+1]#cuda:}" ;;
    --device=*) MUJOCO_EGL_DEVICE_ID="${args[i]#--device=cuda:}" ;;
    --output) out="${args[i+1]}" ;;
    --output=*) out="${args[i]#--output=}" ;;
  esac
done
mkdir -p "$out"
exec "${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}" -u scripts/train_watch_your_step.py "$@" >>"$out/train.log" 2>&1
