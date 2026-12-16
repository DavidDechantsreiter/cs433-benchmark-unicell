#!/usr/bin/env bash
# Create the baselines environment (everything except EpiFoundation and UniCell): python 3.12.
#
#   bash envs/setup_env.sh            # CPU torch, in .venv/
#   TORCH=cu130 bash envs/setup_env.sh  # CUDA 13.0 torch build (as used for the report, on an A100)
#   VENV=/path/to/venv bash envs/setup_env.sh
#
# Uses uv (https://docs.astral.sh/uv/) if installed, otherwise python3.12 -m venv + pip.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$REPO/.venv}"
TORCH="${TORCH:-cpu}"                                   # cpu | cu130 | cu126 ... (PyTorch wheel index name)
INDEX="https://download.pytorch.org/whl/$TORCH"

if command -v uv >/dev/null; then
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" "torch==2.10.0" --index-url "$INDEX"
    uv pip install --python "$VENV/bin/python" -r "$REPO/envs/requirements-baselines.txt"
else
    python3.12 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "torch==2.10.0" --index-url "$INDEX"
    "$VENV/bin/pip" install -r "$REPO/envs/requirements-baselines.txt"
fi
"$VENV/bin/python" -c "import torch, scvi, scib_metrics; print('torch', torch.__version__, '| scvi-tools', scvi.__version__, '| cuda', torch.cuda.is_available())"
echo "done: PYTHON=$VENV/bin/python bash smoke_test.sh"
