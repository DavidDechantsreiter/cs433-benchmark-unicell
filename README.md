# CS-433 ML4Science: baseline benchmark and scBasset Fig. 4 reproduction for UniCell

Code for the baselines and the denoising benchmark in the report: scBasset, PeakVI, EpiFoundation and kNN smoothing
on single-cell ATAC data (ENCODE4 cCRE vocabulary). It covers zero-shot integration (scIB), cell-type annotation
(linear probe) and the scBasset paper's Fig. 4 denoising analyses (4a clustering of denoised profiles, 4b agreement
with RNA, 4c cell-type structure versus RNA agreement). UniCell, the lab's scATAC foundation model, is the method
being compared; its code and checkpoint are not part of this repository.

## What can be run (three tiers)

The data (RCP cluster), the lab's preprocessing and the UniCell checkpoint are not public, so the repository is
organised by what a reader can actually execute:

| tier | what | how |
|---|---|---|
| **1. runs on dummy data** | every pipeline step: scBasset training, zero-shot scIB, linear probe, PeakVI, scVI RNA, variable peaks, scBasset / PeakVI / kNN denoising, Fig. 4a/4b/4c metrics and plots, benchmark bar plots | Docker image or `bash smoke_test.sh` (CPU, ~10 min) |
| **2. real configs** | the exact configs and commands used for the report, with paths as variables, including UniCell inference (with the lab's UniCell checkout) | run order below; needs the data (on RCP: `runai/submit.sh`) |
| **3. not in this repository** | the lab's ENCODE4 cCRE mapping, UniCell's scIB and linear-probe runs, the raw data | described below |

Tier 1 shows that the code runs end to end (imports, configs, file formats, outputs). Its numbers are meaningless:
the dummy data are random, models train for 2 epochs, and a random "UniCell" stand-in fills UniCell's place.

**To reproduce the reported numbers, contact us for RCP access rather than rebuilding the data.** The datasets are
public (see "Data" below), but the inputs every config reads are the lab's preprocessed versions: fragments mapped
onto one vocabulary of 2,348,854 ENCODE4 cCREs, re-counted onto EpiFoundation's own peaks for that model, and HDMA
subsampled to 150,000 cells. That pipeline is not in this repository, and matrices built another way will not match
the report. On the lab's RCP cluster the preprocessed data, the environments and the UniCell checkpoint are already
in place, so tier 2 runs as is (see "On RCP (RunAI)" below). Contact details are in the report.

## Quick start (tier 1)

No GPU, data or cluster access needed. Either route runs the same smoke test.

**With Docker** (any OS, x86_64 or ARM; nothing else to install):

```bash
docker build -t cs433-repro .                                       # a few minutes, CPU packages only
docker run --rm -v "$PWD/smoke_out:/repo/smoke_out" cs433-repro     # runs smoke_test.sh, keeps logs and figures in smoke_out/
```

**Without Docker** (Linux or macOS with bash, and [uv](https://docs.astral.sh/uv/) or Python 3.12; uv fetches
Python 3.12 itself: `curl -LsSf https://astral.sh/uv/install.sh | sh` or `pip install uv`):

```bash
bash envs/setup_env.sh                       # python 3.12 venv in .venv/, CPU torch (see envs/README.md)
PYTHON=.venv/bin/python bash smoke_test.sh   # makes dummy_data/, writes smoke_out/
```

Expected output: one line per step with `OK`, `FAIL` or `SKIP`, then a summary, e.g. `33 OK, 0 FAIL`.
EpiFoundation is `SKIP` (needs a GPU with flash-attn). Logs: `smoke_out/logs/<step>.log`. Figures:
`smoke_out/fig4/{a,b,c}/`, `smoke_out/bars/`.

The dummy data (`dummy/make_dummy_data.py`, seeded, ~5 s, 9 MB) have the real files' schema: binary CSR cells ×
cCREs h5ads with `chr:start-end` cCRE names (or positional names plus a reference, as Buenrostro2018), HDMA-style
`"<Organ> <type>"` L2 labels for all 12 organs, sample batches, a random hg38-named FASTA, a GENCODE-like GTF, a 10x
RNA `.h5` and SFT split manifests.

## Repository layout

```
benchmark/reproduce/scbasset/        scBasset: train + embeddings, zero-shot scIB, linear probe, bar plots
benchmark/reproduce/scbasset/fig4/   Fig. 4: variable peaks, denoising (scBasset, kNN, scVI RNA, UniCell*), metrics, plots
benchmark/reproduce/peakvi/          PeakVI: zero-shot scIB; training + denoising on the scBasset cells/regions (Fig. 4c)
benchmark/reproduce/epifoundation/   EpiFoundation embedding extraction (GPU)
benchmark/unicell_mae_atac/          shared code from the UniCell repository (H. Guo; see Attribution)
configs/dummy/                       configs for the smoke test
configs/paths.env.example            path variables for the real runs
dummy/make_dummy_data.py             dummy inputs + the UniCell stand-in
envs/                                environments (requirements, lock files, setup script)
smoke_test.sh                        tier-1 test
Dockerfile                           tier-1 test in a container (CPU)
runai/                               tier-2 steps as RunAI jobs on RCP (submit.sh, in_pod.sh)
appendix_figures/                    the report's appendix figures (A1, A3) and tables (scIB, ASW per type)
```
`*` `denoise_unicell.py` imports the UniCell model code and loads the checkpoint from the lab's UniCell checkout, so it
runs in tier 2 (on RCP), not in the tier-1 smoke test.

## Real runs (tier 2): order and commands

Set the paths first: `cp configs/paths.env.example configs/paths.env`, edit, then
`set -a; source configs/paths.env; set +a`. `S=benchmark/reproduce/scbasset`, `F=$S/fig4`, `O=$OUTPUT_ROOT`.
GPU steps (an A100 was used): scBasset and PeakVI training, scBasset / UniCell denoising, EpiFoundation.

**On RCP (RunAI).** Clone this repository *inside the lab's UniCell checkout* (default
`/mlbio_scratch/dechants/UniCell/cs433-benchmark-repro`): the environments the report was run with are already
there (`.venv-baselines`, `.venv-epifoundation`, `.venv-unicell`), so nothing is installed again, and the UniCell step
finds `models/` next to it. Each step then runs as a RunAI job in the lab image
(`registry.rcp.epfl.ch/mlbio-dechants/base:v1`) with the `mlbio-scratch` volume mounted: `runai/submit.sh` submits
one (defaults: 1 GPU, 8 CPUs, 128 GB, `.venv-baselines`; override with `GPUS=`, `CPUS=`, `MEMORY=`, `VENV=`,
`UNICELL_DIR=`, see the script's header). Inside the pod, `runai/in_pod.sh` loads `configs/paths.env`, caps all
thread pools at the CPU count, activates the venv and keeps a copy of the output in `$OUTPUT_ROOT/logs/<job>.log`.
1. **Once:** from an interactive pod,
   `cd <your UniCell checkout> && git clone <this repo> cs433-benchmark-repro && echo cs433-benchmark-repro/ >> .git/info/exclude`
   (the last part keeps the clone out of UniCell's `git status`), then create `configs/paths.env` (above), with
   `OUTPUT_ROOT` set to a folder of your own.
2. **Then, for each step in the table below:** submit it as its own job, e.g.
   `runai/submit.sh repro-scib python benchmark/reproduce/scbasset/zero_shot_evaluation.py --config benchmark/reproduce/scbasset/zero_shot_eval.yaml`.
   Commands that use `$OUTPUT_ROOT` or other `paths.env` variables go in single quotes after `bash -c`, so that the
   pod expands them. `GPUS=0` for the CPU-only steps (metrics, plots, kNN). EpiFoundation extraction:
   `VENV=/mlbio_scratch/dechants/UniCell/.venv-epifoundation` (its Python 3.8 lives in `/home/dechants/.local/share/uv`,
   so keep the default home-volume mount).
   Follow with `runai logs -f <job>`; remove with `runai delete job <job>`.

Without a UniCell checkout (clone anywhere on the volume instead, and pass `REPO_DIR=<path>`), build a venv there
once, `GPUS=0 runai/submit.sh repro-env env TORCH=cu130 VENV=<path> bash envs/setup_env.sh`, and pass `VENV=<path>`
to each job.

| report item | commands (in order) | main outputs |
|---|---|---|
| scBasset models (all datasets) | `python $S/zero_shot_extraction.py --config $S/zero_shot_eval.yaml` | `$O/scbasset/srs/<dataset>/`: `model/`, `embeddings.npz`, `regions.{npy,csv}`, training history |
| zero-shot scIB, scBasset | `python $S/zero_shot_evaluation.py --config $S/zero_shot_eval.yaml` | `$O/scbasset/srs/zero_shot/{plot,unit}_metrics.csv` |
| zero-shot scIB, PeakVI | `python benchmark/reproduce/peakvi/zero_shot_integration.py --config benchmark/reproduce/peakvi/zero_shot_eval_rcp.yaml` (trains PeakVI on HDMA and mBDRC, then scores it; GPU) | `$O/peakvi/plot_metrics.csv`. The report's PeakVI scIB rows are the lab's run, shipped in `baseline_numbers/` |
| zero-shot scIB, EpiFoundation | `extract.py --config .../extract_embeddings.yaml` (epifoundation env), then `$S/zero_shot_evaluation.py --config benchmark/reproduce/epifoundation/zero_shot_eval.yaml` | embeddings, `plot_metrics.csv` |
| cell-type annotation (linear probe) | `python $S/supervised_fine_tune_cell_type.py --config $S/supervised_fine_tune_cell_type.yaml` (EpiFoundation: its own yaml) | `$O/scbasset/sft/plot_metrics.csv` |
| benchmark bar plots | `python $S/plot_bars.py --out-dir results/bars` | `zero_shot_scib_*.{pdf,png}`, `sft_cell_type.{pdf,png}` |
| Fig. 4a | `$F/select_variable_peaks.py` (Buenrostro2018: `--var-reference <mBDRC h5ad> --label-key cell_type --n-clusters 10`; HDMA: `--label-key cell_type_L2`, other settings default) → `$F/denoise_scbasset.py --peaks-from ground_truth.npz` → `$F/denoise_knn.py --ks 10 50 200` → (`$F/denoise_unicell.py`, UniCell, see below) → `$F/plot_fig4a.py --zscore` → `$F/cluster_quality.py` → `$F/plot_dendrogram_purity.py` | heatmaps, `cluster_quality_summary.csv`, `dendrogram_purity.pdf` |
| Fig. 4b | `$F/prepare_fig4b.py` → `$F/denoise_rna_scvi.py` → `$F/denoise_scbasset.py` → `$F/denoise_knn.py --smooth ground-truth regions` → `$F/plot_fig4b.py` (raw RNA, and `--rna rna_scvi.npz`) | `fig4b*.pdf`, `*_summary.csv` |
| Fig. 4c | `benchmark/reproduce/peakvi/train.py --config benchmark/reproduce/peakvi/train.yaml` → `$F/denoise_scbasset.py --regions regions.npy` → `$F/prepare_fig4c.py --knn-graph knn_graph.npz` → `$F/plot_fig4c.py` | `fig4c_metrics.csv` (+ bootstrap CIs, `_paired.csv`, `_asw_per_type.csv`, `_table.csv`), `fig4c.pdf` |
| UniCell denoising (4a, 4b, 4c) | `PYTHONPATH=$UNICELL_DIR $UNICELL_DIR/.venv-unicell/bin/python $F/denoise_unicell.py --input <h5ad> --ground-truth ground_truth.npz --calibration global --ccre-frequency-path <ccre_document_frequency.npy> --out ...` (Buenrostro2018 also `--var-reference <mBDRC h5ad>`; GPU; see "UniCell inference" below) | `unicell_denoised.npz` |
| App. Fig. A1 (cluster quality) | after Fig. 4a: `python appendix_figures/figA1_cluster_quality.py --buenrostro <Buenrostro2018 cluster_quality_summary.csv> --hdma <HDMA cluster_quality_summary.csv> --out-dir <dir>` | `figA1_cluster_quality.{pdf,png}`, `figA1_numbers_shown.csv` |
| App. Fig. A3 (UniCell calibrations) | `python appendix_figures/figA3_calibration.py --ground-truth <Buenrostro2018 ground_truth.npz> --unicell <unicell_denoised.npz, global calibration> --out-dir <dir>` (the UniCell file comes from `denoise_unicell.py`) | `figA3_calibration.{pdf,png}` |
| App. table, all scIB metrics | after the bar plots: `python appendix_figures/tab_scib_full.py --scib results/bars/zero_shot_combined.csv --out <dir>/tab_scib_full.tex` | LaTeX table |
| App. table, ASW per cell type | after Fig. 4c: `python appendix_figures/tab_asw_per_type.py --asw-per-type <fig4c_metrics_asw_per_type.csv> --metrics <fig4c_metrics.csv> --out <dir>/tab_asw_per_type.tex` | LaTeX table |

`smoke_test.sh` runs every one of these steps (except EpiFoundation and UniCell, which it replaces with a random stand-in) with the full argument lists; read it
as the worked example of each command. Each script's docstring lists its inputs, outputs and the report's settings.

**UniCell inference** (`fig4/denoise_unicell.py`) needs the UniCell model code (`models/unicell_mae_atac/`) and the
pretrained checkpoint, both private to the lab: run it with the UniCell checkout on `PYTHONPATH` and its
`.venv-unicell` (on RCP: `VENV=$UNICELL_DIR/.venv-unicell runai/submit.sh ... bash -c 'PYTHONPATH=$UNICELL_DIR python ...'`).
Its outputs (`unicell_denoised*.npz`: cells × cCREs probabilities, global calibration = sigmoid(logits − cCRE offset −
median cell constant)) are the UniCell rows of Fig. 4a/4b/4c. All reported UniCell results use the
`frag1000_tss4_frip0.2_friv0.4_ns4` checkpoint at step 400k, which the script names explicitly. Run from this
repository, it reproduced the reported Buenrostro Fig. 4a matrix to 2e-6; the HDMA and PBMC10k runs were not repeated.

Report settings worth knowing:
- scBasset: scvi-tools 1.5.2 `SCBASSET`, bottleneck 32, regions open in ≥ 5% of cells, `batch_key` = sample,
  early stopping on training AUROC (patience 50), except HDMA: batch 64, 1,000 epochs, no early stopping.
- HDMA labels are the L2 annotation (`cell_type_L2`); scIB is computed within each organ and averaged.
- kNN smoothing: Signac TF-IDF → SVD(50) → depth component dropped → cosine kNN; each cell = mean of itself and its
  k − 1 neighbours. Main figures: k = 200 (4a), k = 50 and 200 (4b, 4c); k = 10 in the supplementary tables.
- UniCell probabilities use the global calibration everywhere (4a, 4b, 4c).
- Fig. 4c CIs: percentile bootstrap, 1,000 resamples of cells (genes for per-gene r).

**Checked on the real data (2026-12-17):** every tier-2 step above was run from this repository. Metrics and plots recomputed from the shipped models and denoised matrices match the report: the Fig. 4a/4b/4c metric CSVs, the kNN matrices, the bar-plot tables, the linear probe (with the L2 split) and the re-extracted EpiFoundation mBDRC embeddings are identical, and scIB differs by < 1e-4 (kBET is stochastic). Training steps (scBasset, PeakVI, scVI, EpiFoundation) were started and checked through their first epoch. The appendix figures and tables, regenerated from the report's outputs with `appendix_figures/`, are identical to the report's (pixel-identical PNGs, identical LaTeX). Two known sources of small differences: (1) scBasset denoising on a GPU reproduces up to float noise (r > 0.9999997); (2) on HDMA (150k cells), `select_variable_peaks.py` depends on the number of BLAS/OpenMP threads (about 98% of the 1,000 peaks agree), so use the shipped `ground_truth.npz` to reproduce the HDMA panel exactly.

## Not in this repository (tier 3)

- **UniCell's scIB and linear-probe numbers** come from the lab's evaluation runs
  (`baseline_numbers/*_with_unicell.csv`); this repository does not rerun them. Note that
  `plot_zero_shot_integration.py` still defaults `--eval-cache-dir` to a lab-internal cache built from an earlier
  checkpoint (frag500, step 20k); pass `--eval-cache-dir` explicitly rather than relying on that default.
- **ENCODE4 mapping:** all datasets were mapped by the lab onto one vocabulary of 2,348,854 ENCODE4 cCREs (fragments
  → cell × cCRE matrices). The configs read these h5ads; the mapping pipeline is not included.
- **Data:** all on the lab's RCP storage, preprocessed as described above (ask us for access rather than rebuilding
  them). Original sources:
  - PBMC10k multiome: 10x Genomics public datasets.
  - Buenrostro2018 (human hematopoiesis, scATAC-seq): Buenrostro et al., *Cell* 173, 1535–1548 (2018),
    doi:10.1016/j.cell.2018.03.074.
  - HDMA (Human Development Multiomic Atlas, 817,740 fetal cells, 12 organs): Liu et al., *Nature* 653, 1240–1253
    (2026), doi:10.1038/s41586-026-10326-9.
  - mBDRC (human renal cortex, 10x multiome): Acera-Mateos et al., bioRxiv (2025), doi:10.1101/2025.03.06.637075.

## Attribution

`benchmark/unicell_mae_atac/` (`evaluation_utils.py`, `config.py`, `supervised_fine_tune_cell_type.py`, `plot/`) is
copied unchanged from the UniCell repository by Hang Guo, with his permission, so that imports resolve; its
`baseline_numbers/` CSVs hold the benchmark numbers of all methods. `prepare_fig4b.py` contains three functions
copied from his `zero_shot_a2r.py` (`promoter_weights`, `read_gene_table`, `read_rna_counts`). scBasset and PeakVI
are the scvi-tools implementations; EpiFoundation is UCSC-VLAA/EpiFoundation.
