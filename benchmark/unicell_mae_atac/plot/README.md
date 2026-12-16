# UniCell MAE ATAC v2 plots

The CSV files in `baseline_numbers/` contain only the values used by these
plots. Zero-shot values are computed with the shared scIB evaluator; the other
tables retain their task-specific provenance.

Run the plotting entrypoints from any working directory:

```bash
python benchmark/unicell_mae_atac/plot/plot_zero_shot_integration.py \
  --eval-cache-dir /path/to/eval_cache
python benchmark/unicell_mae_atac/plot/plot_sft_cell_type_annotation.py \
  --eval-cache-dir /path/to/eval_cache
python benchmark/unicell_mae_atac/plot/plot_data_imputation.py \
  --eval-cache-dir /path/to/eval_cache
python benchmark/unicell_mae_atac/plot/plot_unseen_genetic_perturbation.py \
  --eval-cache-dir /path/to/eval_cache
python benchmark/unicell_mae_atac/plot/plot_out_of_sample_perturbation_prediction.py \
  --eval-cache-dir /path/to/unicell/eval_cache \
  --epiagent-eval-cache-dir /path/to/epiagent/eval_cache \
  --pert-mean-eval-cache-dir /path/to/pert_mean/eval_cache
python benchmark/unicell_mae_atac/plot/plot_zero_shot_a2r.py \
  --eval-cache-dir /path/to/unicell/eval_cache \
  --baseline-dir /path/to/reproduce_epiagent_zero_shot_a2r \
  --eval-data-root /path/to/eval_data_root
```

The first three commands merge their checked-in baseline table with the task's
root `plot_metrics.csv`. The unseen genetic perturbation command instead scans
`<task>/<dataset>/plot_metrics.csv` files directly. All added results are
labeled `UniCell (ours)`. The `--eval-cache-dir` value may be either the common
eval-cache root or the corresponding task subdirectory. Each command writes one
PDF under `figures/`; use `--input` to override the baseline CSV and `--output`
to choose another PDF destination. The zero-shot command instead writes one
scIB table per dataset, `zero_shot_integration_<dataset>.pdf`, under
`--output-dir`.

The supervised cell-type plot infers the displayed methods and bar widths from
the rows present in the selected CSV files. Its configured method list controls
ordering only. The zero-shot tables show every method present for a dataset,
sorted by the total score, and require all 12 metrics of every method.

The data-imputation plot follows the same rule: it discovers methods from the
selected CSV files, uses its configured method list only for preferred order,
and assigns fallback colors to additional methods. Each panel derives its
displayed methods from the rows available for that comparison.

The out-of-sample stimulated perturbation command is restricted to Perturbed
mean, EpiAgent, and UniCell. It loads all three eval-cache directories and can
optionally merge an additional quantitative `--input` table. Its PDF contains
the four fold-level metrics, a row of Mono-1 Top-1000 DA change regressions,
and a row of method-specific UMAPs. Pert_mean+PCA contributes a single
predicted point to its PCA-proxy UMAP.

The zero-shot ATAC-to-RNA command reads the UniCell, EpiAgent and Raw method
folders plus the shared prepared directory (labels, RNA UMAP, RNA reference
metrics) and writes four PDFs: `zero_shot_a2r_metrics_<dataset>.pdf` (bars of
the five biology metrics, RNA as a dashed reference for marker annotation),
`zero_shot_a2r_umap_<dataset>.pdf` (RNA and gene-activity UMAPs by L2 type),
`zero_shot_a2r_joint_umap_<dataset>.pdf` (measured RNA and ATAC in the Seurat
co-embedding UMAP) and `zero_shot_a2r_open_not_expressed_<dataset>.pdf`
(UniCell, one panel per configured cell type, open-but-not-expressed HVG genes
labelled). Numbers are in the methods' `metrics.csv`.

## CSV schemas

Dataset identifiers are lowercase (`buenrostro`, `kanemaru`, `li2023b`, `hdma`,
`mbdrc`); each plot maps them to display names. A figure shows only the
datasets present in the selected UniCell eval cache, so one baseline table can
serve both the original datasets and HDMA/mBDRC.

- `zero_shot_integration.csv`: `model`, `model_label`, `dataset`, `metric`,
  `value`, the concatenated `plot_metrics.csv` of the EpiAgent, PCA, and PeakVI
  zero-shot runs; it does not exist until those runs finish. Metrics are
  `isolated_labels`, `leiden_nmi`, `leiden_ari`, `silhouette_label`, `clisi`,
  `bras`, `ilisi`, `kbet`, `graph_connectivity`, `batch_correction`,
  `bio_conservation`, and `total`.
- `sft_cell_type_annotation.csv`: the same columns; the current baseline set is
  PCA and EpiAgent, and metrics are `accuracy` and
  `f1_macro`.

These method sets describe the new tables, not a plotting restriction. Any
additional or legacy method identifier present in a selected CSV is retained
and assigned a fallback color when it has no explicit palette entry.
- `data_imputation.csv`: `model`, `dataset`, `comparison`, `pearson_r`; each
  row is one cell or cCRE observation used by a violin plot. The current
  baseline set is EpiAgent and PCA on Buenrostro2018 and mBDRC. EpiAgent uses
  the original EpiAgent cCRE vocabulary and PCA uses Encode4, so their
  `ccre_imputed_vs_raw` panels cover different cCRE sets.
- `unseen_genetic_perturbation.csv`: one long table selected by `plot_type`.
  Direction-accuracy rows use `n_top_da` as the per-direction count: Top-100
  means 100 opening plus 100 closing cCREs. Pearson rows use `peak_set` to distinguish
  all 50,000 cCREs from the Top 1,000 DA cCREs and use the
  `mean_accessibility` metric. The figure includes a lower-left note that the
  EpiAgent and Encode4 UniCell results currently use different cCRE
  vocabularies.
- OSP combines any `--input` table with the three methods'
  `stimulated_perturbation/plot_metrics.csv` files. They use
  the same long-table schema with `plot_type`, `cell_type`, `method`,
  `feature_set`, `n_top_da`, `n_features`, `metric`, and `value` fields.

The ATAC-GFM release references scBasset plot-number files, but those CSV files
are not present in the local release tree, so no scBasset values are included.
