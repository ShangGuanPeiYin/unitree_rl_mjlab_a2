#!/usr/bin/env bash
# Run a bounded CPU regression in an already prepared Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
case "${1:-quick}" in
  push-check)
    branch=$(git symbolic-ref --quiet --short HEAD) || { echo "Detached HEAD" >&2; exit 1; }
    expected=""
    if [[ -n "$expected" && "$branch" != "$expected" ]]; then
      echo "Wrong branch" >&2; exit 1
    fi
    remote=$(git remote get-url --push --all origin)
    case "$remote" in
      git@github.com:ShangGuanPeiYin/unitree_rl_mjlab_a2|git@github.com:ShangGuanPeiYin/unitree_rl_mjlab_a2.git|https://github.com/ShangGuanPeiYin/unitree_rl_mjlab_a2|https://github.com/ShangGuanPeiYin/unitree_rl_mjlab_a2.git) ;;
      *) echo "Unexpected push destination" >&2; exit 1 ;;
    esac
    git diff --cached --quiet || { echo "Staged changes remain" >&2; exit 1; }
    base=$(git rev-parse --verify "refs/remotes/origin/$branch^{commit}") || {
      echo "Verify remote branch independently before first push" >&2; exit 1; }
    git merge-base --is-ancestor "$base" HEAD || { echo "Diverged history" >&2; exit 1; }
    [[ $(git rev-list --count "$base..HEAD") == 1 && $(git rev-list --count --merges "$base..HEAD") == 0 ]] || {
      echo "Expected one non-merge task commit. Inspect outgoing history" >&2; exit 1; }
    git diff --name-status "$base" HEAD
    echo "Local check only. Verify live remote, task scope and authorization before push."
    exit 0
    ;;
  quick|cpu) ;;
  *) echo "Usage: bash scripts/check.sh [quick|cpu|push-check]" >&2; exit 2 ;;
esac
exec python -B -m pytest -q -p no:cacheprovider tests/test_matched_cuda_driver.py
