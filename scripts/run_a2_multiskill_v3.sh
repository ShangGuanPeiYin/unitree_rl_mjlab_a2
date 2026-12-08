#!/usr/bin/env bash
# Launch or resume the single approved V3 experiment on its bound physical GPU.
# Run inside tmux. No automatic retry for CUDA, accounting or training errors.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MUJOCO_GL=egl
unset DISPLAY CUDA_VISIBLE_DEVICES
python_bin="${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}"
root=logs/a2_multiskill
old="$root/recovery_v2_N4096_heuristic_from800/arms/heuristic"
project="$root/recovery_v3_N8096_heuristic_from900"
uuid=GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d
if (( $# )) && ! [[ $# == 1 && "$1" == --bootstrap ]]; then
    echo "Usage: $0 [--bootstrap]" >&2
    exit 2
fi
mkdir -p "$project"
exec 9>>"$project/train.log"
flock -n 9 || { echo 'V3 launcher already running' >&2; exit 1; }
exec > >(tee -a "$project/train.log") 2>&1
echo "$(date -Is) [V3] 检查续训来源与共享 GPU 资源"
run_worker() {
    local -a source_args=()
    if [[ ! -f "$project/continuation.json" ]]; then
        [[ -f "$old/evaluations/round_000900/complete.json" ]] || { echo 'V2 round 900 evaluation incomplete'; exit 1; }
        source_args=(--continue-from "$(realpath -e "$old/round_000900_002.pt")")
    fi
    while :; do
        read -r index free_mib <<<"$(nvidia-smi --id="$uuid" --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',')"
        [[ $index == 1 && $free_mib =~ ^[0-9]+$ ]] || { echo 'GPU identity or telemetry invalid'; exit 1; }
        if (( free_mib >= 9216 )) &&
                flock -n "${TMPDIR:-/tmp}/a2_physical_${uuid}.lock" true; then
            break
        fi
        echo "$(date -Is) [V3] 等待执行锁或空闲显存 GPU1=${free_mib}MiB"
        sleep 60
    done
    # The worker itself obtains and holds the authoritative lease during execution.
    "$python_bin" -u scripts/with_matched_cuda_driver.py \
        --mode train --training-profile recovery-v3 --perception heuristic --skip-teacher-evaluation \
        --device cuda:1 --num-envs 8096 --rollout 48 --seed 42 --threads 2 \
        --output "$project" "${source_args[@]}" "$@"
}

while :; do
    next=$("$python_bin" scripts/verify_a2_multiskill_v3.py "$project")
    read -r action round <<<"$next"
    case "$action" in
        long) break ;;
        run) run_worker --stop-after "$round" ;;
        check) ;;
        *) exit 2 ;;
    esac
    "$python_bin" scripts/verify_a2_multiskill_v3.py "$project" "$round"
done
run_worker
