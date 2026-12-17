#!/usr/bin/env bash
# Runs inside the RunAI pod (started by runai/submit.sh, or by hand in an interactive pod):
#   bash runai/in_pod.sh <command...>
# Goes to the repo root, loads configs/paths.env, caps thread pools at $THREADS, activates $VENV if it exists,
# runs the command and keeps a copy of its output in $OUTPUT_ROOT/logs/<job>.log (pod logs vanish with the job).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# the pod reports every core of the node (e.g. 124); only the requested ones are ours
T="${THREADS:-4}"
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T NUMBA_NUM_THREADS=$T
export MPLBACKEND=Agg
# uv keeps its Python builds and cache on the scratch volume, so a venv built in one pod still works in the next
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$REPO/.uv/python}" UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO/.uv/cache}"

if [ -f configs/paths.env ]; then
    set -a; source configs/paths.env; set +a
else
    echo "[in_pod] warning: configs/paths.env not found (cp configs/paths.env.example configs/paths.env, then edit)" >&2
fi
# default venv: the UniCell checkout's .venv-baselines (this repo cloned inside it), else this repo's .venv
export UNICELL_DIR="${UNICELL_DIR:-$(dirname "$REPO")}"
if [ -z "${VENV:-}" ]; then
    if [ -x "$UNICELL_DIR/.venv-baselines/bin/python" ]; then VENV="$UNICELL_DIR/.venv-baselines"; else VENV="$REPO/.venv"; fi
fi
if [ -x "$VENV/bin/python" ]; then export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
else echo "[in_pod] warning: no venv at $VENV (build one: envs/setup_env.sh)" >&2; fi

JOB="${JOB_NAME:-manual}"
LOG=/dev/null
if [ -n "${OUTPUT_ROOT:-}" ]; then mkdir -p "$OUTPUT_ROOT/logs"; LOG="$OUTPUT_ROOT/logs/$JOB.log"; fi
{
    echo "[in_pod] $(date -Is) job=$JOB host=$(hostname) threads=$T"
    echo "[in_pod] python=$(command -v python || echo none) gpu=$(nvidia-smi -L 2>/dev/null | head -1 || true)"
    echo "[in_pod] cmd: $*"
} | tee -a "$LOG"
set +e
"$@" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[in_pod] $(date -Is) exit $rc" | tee -a "$LOG"
exit "$rc"
