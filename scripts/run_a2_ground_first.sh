#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MUJOCO_GL=egl
unset DISPLAY CUDA_VISIBLE_DEVICES
out=logs/a2_multiskill/d3_ground_first_N8096
mkdir -p "$out"
exec 9>>"$out/launcher.lock"
flock -n 9
exec >>"$out/train.log" 2>&1
# Wait for the same physical device as the other formal multi-skill runs.
while true; do
    free_mib=$(nvidia-smi --id=GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free_mib =~ ^[0-9]+$ ]] || exit 1
    if (( free_mib >= 9216 )) && flock -n "${TMPDIR:-/tmp}/a2_physical_GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d.lock" true; then
        break
    fi
    echo "$(date -Is) waiting for GPU 1: ${free_mib} MiB free"
    sleep 60
done
exec "${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}" -u scripts/train_a2_ground_first.py "$@"
