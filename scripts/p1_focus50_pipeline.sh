#!/usr/bin/env bash
# Run from a detached session. Keep all input artifacts read-only.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS=2 MUJOCO_GL=egl PYTHONPATH=.
python_bin="${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}"
output=logs/a2_v10/p1_focus50_regrade_v2
mkdir -p "$output"
exec nohup setsid --wait "$python_bin" -u scripts/p1_focus_sequence.py \
    logs/a2_v10/p1_focus_import175 \
    --approved-run-sha256 2fb8a931004f3c5d5a1797ef3ec852d98942febb03f7338a433a88fc185149ad \
    --regrade-50 d59f19c12af2016ab452b1760decd8e29cb977202aca0423a8204fdf134ac58a \
                 b2356462cae8213d2abcc6547bafca58b6b60ebec8f7cebb11bb1f53fc95a24d \
    --output-dir "$output" --p2-output-dir logs/a2_v10/p2_focus50_N4096 \
    </dev/null >>"$output/pipeline.log" 2>&1
