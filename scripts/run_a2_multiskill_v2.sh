#!/usr/bin/env bash
# Launch or resume the single approved V2 experiment on its bound physical GPU.
# Run inside tmux. No automatic retry for CUDA, accounting or training errors.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MUJOCO_GL=egl
unset DISPLAY CUDA_VISIBLE_DEVICES
python_bin="${A2_PYTHON:-$HOME/miniconda3/envs/a2/bin/python}"
root=logs/a2_multiskill
old="$root/recovery_v1_N4096_heuristic_from500/arms/heuristic"
project="$root/recovery_v2_N4096_heuristic_from800"
uuid=GPU-f948f612-bdc7-7c1c-0e5f-a2bb0584c03d
bootstrap=false
if [[ $# == 1 && "$1" == --bootstrap ]]; then
    bootstrap=true
    shift
elif (( $# )) && ! [[ $# == 2 && "$1" == --stop-after && "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 [--bootstrap | --stop-after ROUND]" >&2
    exit 2
fi
mkdir -p "$project"
exec 9>>"$project/train.log"
flock -n 9 || { echo 'V2 launcher already running' >&2; exit 1; }
exec > >(tee -a "$project/train.log") 2>&1
echo "$(date -Is) [V2] 检查续训来源与共享 GPU 资源"
run_worker() {
    local -a source_args=()
    if [[ ! -f "$project/continuation.json" ]]; then
        [[ -f "$old/evaluations/round_000800/complete.json" ]] || { echo 'V1 round 800 evaluation incomplete'; exit 1; }
        source_args=(--continue-from "$(realpath -e "$old/latest.pt")")
    fi
    while :; do
        read -r index free_mib <<<"$(nvidia-smi --id="$uuid" --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',')"
        [[ $index == 1 && $free_mib =~ ^[0-9]+$ ]] || { echo 'GPU identity or telemetry invalid'; exit 1; }
        host_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
        if (( free_mib >= 9216 && host_kib >= 18874368 )) &&
                flock -n "${TMPDIR:-/tmp}/a2_physical_${uuid}.lock" true; then
            break
        fi
        echo "$(date -Is) [V2] 等待执行锁或可用资源 GPU1=${free_mib}MiB 主机=$((host_kib/1024))MiB"
        sleep 60
    done
    # The worker itself obtains and holds the authoritative lease during execution.
    "$python_bin" -u scripts/with_matched_cuda_driver.py \
        --mode train --training-profile recovery-v2 --perception heuristic --skip-teacher-evaluation \
        --device cuda:1 --num-envs 4096 --rollout 48 --seed 42 --threads 2 \
        --output "$project" "${source_args[@]}" "$@"
}

if "$bootstrap"; then
    for round in 801 802 805; do
        run_worker --stop-after "$round"
        "$python_bin" scripts/verify_a2_multiskill_v2.py "$project" "$round"
    done
fi
run_worker "$@"
