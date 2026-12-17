# Environments

Two Python environments were used for the report. Both are pinned from the exact environments the results were
produced with (`*.lock.txt` = `uv pip freeze` of those environments).

| environment | python | used for | file |
|---|---|---|---|
| baselines | 3.12 | scBasset, PeakVI, scVI RNA, scIB (scib-metrics), linear probe, kNN, all Fig. 4 scripts, plots, smoke test | `requirements-baselines.txt` (lock: `baselines.lock.txt`) |
| baselines, CPU | 3.12 | the same without the CUDA-only RAPIDS packages (unused by the code): smoke test, Docker image | `requirements-cpu.txt` |
| epifoundation | 3.8 | EpiFoundation embedding extraction only (NVIDIA GPU + flash-attn) | `requirements-epifoundation.txt` (lock: `epifoundation.lock.txt`) |

UniCell inference ran in the lab's own environment (UniCell repository, not included; see the main README, tier 3).

## Baselines (needed for the smoke test)

```bash
bash envs/setup_env.sh                  # creates .venv/ with the CPU build of torch 2.10.0
TORCH=cu130 bash envs/setup_env.sh      # or the CUDA 13.0 build used for the report (A100)
PYTHON=.venv/bin/python bash smoke_test.sh
```

With the CPU build (default), `setup_env.sh` installs `requirements-cpu.txt`; with a CUDA build, `requirements-baselines.txt`.
`setup_env.sh` uses [uv](https://docs.astral.sh/uv/) when it is installed and falls back to `python3.12 -m venv` +
pip. Manually:

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r envs/requirements-baselines.txt
```

Tested: a fresh uv environment from these two commands runs the full smoke test (CPU, about 10 minutes).
Differences from the lock file: torch is installed from the PyTorch index (CPU or CUDA build), and the `nvidia-*` /
`cuda-*` / `triton` packages of the CUDA build are left out.

## EpiFoundation (GPU only)

Needs Linux x86_64, an NVIDIA GPU with bf16 (A100 used) and CUDA 12.x drivers.

```bash
python3.8 -m venv .venv-epifoundation
.venv-epifoundation/bin/pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu121
.venv-epifoundation/bin/pip install -r envs/requirements-epifoundation.txt     # includes the flash-attn 2.6.3 wheel

# model code and the public checkpoint (UCSC-VLAA/EpiFoundation; code at commit 0c2c504 was used)
git clone https://github.com/UCSC-VLAA/EpiFoundation $MODEL_DIR/epifoundation/EpiFoundation
git clone https://huggingface.co/UCSC-VLAA/EpiFoundation $MODEL_DIR/epifoundation/epifoundation_hf   # pretrain.pth, vocab/
python benchmark/reproduce/epifoundation/vocab2bed.py        # peak vocabulary -> $EVAL_DATA_ROOT/epifoundation/epifoundation_peaks.bed
.venv-epifoundation/bin/python benchmark/reproduce/epifoundation/extract.py \
    --config benchmark/reproduce/epifoundation/extract_embeddings.yaml --self-test   # one toy forward pass
```

The smoke test reports EpiFoundation as SKIP: it cannot run without a GPU and flash-attn.
