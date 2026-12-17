#!/usr/bin/env bash
# Tier 2 on RCP: run one step of the real-data pipeline as a RunAI job (lab image, scratch volume, GPU).
# Run it where you run `runai` (RunAI CLI, logged in). The command runs from the repo root inside the pod, through
# runai/in_pod.sh (paths.env, thread caps, venv, log copy under $OUTPUT_ROOT/logs/).
#
#   runai/submit.sh <job-name> <command...>
#
#   GPUS=0 VENV=<new venv> runai/submit.sh repro-env  env TORCH=cu130 VENV=<new venv> bash envs/setup_env.sh
#                                       # only if the UniCell checkout has no .venv-baselines yet
#   runai/submit.sh repro-scib python benchmark/reproduce/scbasset/zero_shot_evaluation.py \
#                                  --config benchmark/reproduce/scbasset/zero_shot_eval.yaml
#   runai/submit.sh repro-4a   bash -c 'python benchmark/reproduce/scbasset/fig4/plot_fig4a.py --zscore ... $OUTPUT_ROOT/...'
#   VENV=/mlbio_scratch/dechants/UniCell/.venv-unicell runai/submit.sh repro-unicell \
#       bash -c 'PYTHONPATH=$UNICELL_DIR python benchmark/reproduce/scbasset/fig4/denoise_unicell.py ...'   # UniCell inference
#
# Variables like $OUTPUT_ROOT would be expanded on THIS machine; to expand them in the pod (from paths.env), put the
# command in single quotes after bash -c, as in the last example.
# Follow and clean up:  runai logs -f <job-name>   |   runai describe job <job-name>   |   runai delete job <job-name>
#
# Settings (environment variables; defaults = the lab's dev.sh):
set -euo pipefail
IMAGE="${IMAGE:-registry.rcp.epfl.ch/mlbio-dechants/base:v1}"   # provides uv; Python itself lives on the volume
POOL="${POOL:-default}"
GPUS="${GPUS:-1}"                    # 0 for the CPU-only steps (metrics, plots, kNN)
CPUS="${CPUS:-8}"                    # also the thread cap inside the pod (OMP/MKL/OpenBLAS/numba)
MEMORY="${MEMORY:-128G}"
SCRATCH_PVC="${SCRATCH_PVC:-mlbio-scratch}"; SCRATCH_PATH="${SCRATCH_PATH:-/mlbio_scratch}"
HOME_PVC="${HOME_PVC-home}";          HOME_PATH="${HOME_PATH:-/home/dechants}"   # HOME_PVC= (empty) to not mount
UNICELL_DIR="${UNICELL_DIR:-/mlbio_scratch/dechants/UniCell}"   # UniCell checkout (as the POD sees it): venvs, models/
REPO_DIR="${REPO_DIR:-$UNICELL_DIR/cs433-benchmark-repro}"       # this repo, cloned inside the UniCell checkout
VENV="${VENV:-$UNICELL_DIR/.venv-baselines}"   # EpiFoundation: VENV=$UNICELL_DIR/.venv-epifoundation; UniCell: .venv-unicell

if [ $# -lt 2 ]; then sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
NAME=$1; shift

args=(submit "$NAME" -i "$IMAGE" -g "$GPUS" --node-pools "$POOL" --cpu "$CPUS" --memory "$MEMORY" --large-shm
      --existing-pvc "claimname=$SCRATCH_PVC,path=$SCRATCH_PATH"
      -e "THREADS=$CPUS" -e "VENV=$VENV" -e "UNICELL_DIR=$UNICELL_DIR")
if [ -n "$HOME_PVC" ]; then args+=(--existing-pvc "claimname=$HOME_PVC,path=$HOME_PATH"); fi
args+=(--command -- bash "$REPO_DIR/runai/in_pod.sh" "$@")

printf "runai"; printf " %q" "${args[@]}"; echo
runai "${args[@]}"
echo "Submitted $NAME. Follow: runai logs -f $NAME   Delete when done: runai delete job $NAME"
