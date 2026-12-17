#!/usr/bin/env bash
# Create the baselines environment (everything except EpiFoundation and UniCell): python 3.12.
#
#   bash envs/setup_env.sh            # CPU torch, in .venv/
#   TORCH=cu130 bash envs/setup_env.sh  # CUDA 13.0 torch build (as used for the report, on an A100)
#   VENV=/path/to/venv bash envs/setup_env.sh
#
# Uses uv (https://docs.astral.sh/uv/) if installed, otherwise python3.12 -m venv + pip.
# CPU builds install requirements-cpu.txt (no CUDA-only RAPIDS packages); CUDA builds requirements-baselines.txt.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$REPO/.venv}"
TORCH="${TORCH:-cpu}"                                   # cpu | cu130 | cu126 ... (PyTorch wheel index name)
INDEX="https://download.pytorch.org/whl/$TORCH"
if [ "$TORCH" = cpu ]; then REQ="$REPO/envs/requirements-cpu.txt"; else REQ="$REPO/envs/requirements-baselines.txt"; fi

if ! command -v uv >/dev/null && ! command -v python3.12 >/dev/null; then
    echo "error: needs uv (it downloads Python 3.12 itself) or python3.12, and neither was found." >&2
    echo "  install uv:  curl -LsSf https://astral.sh/uv/install.sh | sh   (or: pip install uv), then re-run" >&2
    echo "  or skip local setup and use Docker:  docker build -t cs433-repro . && docker run --rm cs433-repro" >&2
    exit 1
fi

if command -v uv >/dev/null; then
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" "torch==2.10.0" --index-url "$INDEX"
    uv pip install --python "$VENV/bin/python" -r "$REQ"
else
    python3.12 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "torch==2.10.0" --index-url "$INDEX"
    "$VENV/bin/pip" install -r "$REQ"
fi
"$VENV/bin/python" -c "import torch, scvi, scib_metrics; print('torch', torch.__version__, '| scvi-tools', scvi.__version__, '| cuda', torch.cuda.is_available())"
echo "done: PYTHON=$VENV/bin/python bash smoke_test.sh"
