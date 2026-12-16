"""Fig. 4b: per-cell agreement between ATAC (raw or denoised) and RNA, PBMC10k multiome.

Reads the folder written by prepare_fig4b.py:
    ground_truth.npz      X (cells x promoter cCREs, 0/1), obs_names, var_names, labels, depth
    promoter_weights.npz  genes x promoter cCREs, 1/n for each of a gene's n promoter cCREs
    rna_counts.npz        cells x genes, same cell order as ground_truth, same gene order as genes.tsv
    genes.tsv             one row per gene, with an 'hvg' column
plus one or more denoised matrices, NAME=path.npz with X, obs_names, var_names (aligned by name).

RNA reference: the raw counts (rna_counts.npz) by default, or with --rna a denoised RNA matrix such as the
scVI output of denoise_rna_scvi.py (rna_scvi.npz: X, obs_names, var_names = genes.tsv gene_id, aligned by name).
The scBasset paper correlates against scVI-denoised RNA.

For raw and every method:
    1. gene score = mean of the gene's promoter cCREs            (values x weights^T)
    2. keep HVGs; scale gene scores and RNA to 1e4 per cell, log2(x + 1)   (as Hang's a2r_metrics)
    3. per-cell Pearson across genes  (= a2r's single_cell_cross_gene_r)  and per-gene Pearson across cells
Plot (Hang's plot_utils style, 3.5 in wide): raw r (x) vs method r (y), one dot per cell, coloured by log10 depth,
one-sided Wilcoxon (method > raw).
Writes <out>.pdf/.png and <out>_summary.csv (the per-cell / per-gene numbers for panel c); <out> defaults to
fig4b, or fig4b_<rna file stem> with --rna (e.g. fig4b_rna_scvi), so the two references don't overwrite each other.

Run with .venv-baselines:
    python benchmark/reproduce/scbasset/fig4/plot_fig4b.py \
        --data-dir /mlbio_scratch/dechants/outputs/fig4/b/pbmc10k \
        --denoised scBasset=/mlbio_scratch/dechants/outputs/fig4/b/pbmc10k/scbasset_denoised.npz \
                   "UniCell MAE"=/mlbio_scratch/dechants/outputs/fig4/b/pbmc10k/unicell_denoised.npz \
        [--rna /mlbio_scratch/dechants/outputs/fig4/b/pbmc10k/rna_scvi.npz]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "unicell_mae_atac" / "plot"))
from plot_utils import add_panel_label, apply_plot_style, save_figure  # noqa: E402  (Hang's style; Agg backend)
import matplotlib.pyplot as plt  # noqa: E402

# kNN smoothing baseline (denoise_knn.py): not in Hang's METHOD_COLORS; shared by the Fig. 4 plots. Method names
# avoid "=" because NAME=path arguments split at the first "="
KNN_COLORS = {"kNN-10": "#F7E1A1", "kNN-50": "#F2CF73", "kNN-200": "#E5A823"}
KNN_LABELS = {"kNN-10": "kNN (k = 10)", "kNN-50": "kNN (k = 50)", "kNN-200": "kNN (k = 200)"}

def normalize_total(values, target=1e4):
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values * target, total, out=np.zeros_like(values), where=total > 0)

# row-wise Pearson of two [n, m] matrices (NaN where a row is constant)
def rowwise_pearson(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def load_matrix(path, cells, ccres):
    """X of an .npz, reordered to the given cell and cCRE names."""
    z = np.load(path, allow_pickle=False)
    rows = pd.Index(z["obs_names"].astype(str)).get_indexer(cells)
    cols = pd.Index(z["var_names"].astype(str)).get_indexer(ccres)
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError(f"{path}: {(rows < 0).sum()} cells and {(cols < 0).sum()} cCREs not found")
    return np.asarray(z["X"][rows][:, cols], dtype=np.float32)


def correlations(values, weights, hvg, log_rna):
    """Per-cell and per-gene Pearson between promoter gene scores and RNA, over the HVGs."""
    scores = np.asarray((weights @ values.T).T)[:, hvg]           # cells x HVGs
    log_scores = np.log2(normalize_total(scores) + 1)
    return rowwise_pearson(log_scores, log_rna), rowwise_pearson(log_scores.T, log_rna.T)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder written by prepare_fig4b.py")
    p.add_argument("--denoised", nargs="+", required=True, help='NAME=path.npz, e.g. scBasset=/.../x.npz')
    p.add_argument("--rna", help="denoised RNA reference .npz (X, obs_names, var_names), e.g. rna_scvi.npz from "
                                 "denoise_rna_scvi.py (default: raw counts, rna_counts.npz)")
    p.add_argument("--out", help="output figure (default: <data-dir>/fig4b.pdf, or fig4b_<rna stem>.pdf with --rna)")
    args = p.parse_args()

    data = Path(args.data_dir)
    gt = np.load(data / "ground_truth.npz", allow_pickle=False)
    cells, ccres = gt["obs_names"].astype(str), gt["var_names"].astype(str)
    depth = gt["depth"]
    weights = sparse.load_npz(data / "promoter_weights.npz").tocsr()
    genes = pd.read_csv(data / "genes.tsv", sep="\t")
    rna = sparse.load_npz(data / "rna_counts.npz").tocsr()
    if weights.shape != (len(genes), len(ccres)) or rna.shape != (len(cells), len(genes)):
        raise ValueError(f"shape mismatch: weights {weights.shape}, rna {rna.shape}, "
                         f"{len(cells)} cells, {len(genes)} genes, {len(ccres)} cCREs")
    hvg = genes["hvg"].to_numpy(bool)
    if args.rna:
        rna_hvg = load_matrix(args.rna, cells, genes["gene_id"].astype(str).to_numpy()[hvg])
        reference = Path(args.rna).name
    else:
        rna_hvg = rna[:, hvg].toarray()
        reference = "rna_counts.npz (raw)"
    log_rna = np.log2(normalize_total(rna_hvg.astype(np.float64)) + 1)
    print(f"[setup] {len(cells):,} cells | {hvg.sum():,} HVGs | {len(ccres):,} promoter cCREs | "
          f"RNA reference: {reference}", flush=True)

    raw_cell, raw_gene = correlations(np.asarray(gt["X"], dtype=np.float32), weights, hvg, log_rna)
    rows = [{"method": "raw", "mean_cell_r": np.nanmean(raw_cell), "median_cell_r": np.nanmedian(raw_cell),
             "mean_gene_r": np.nanmean(raw_gene)}]
    results = []
    for spec in args.denoised:
        name, path = spec.split("=", 1)
        cell_r, gene_r = correlations(load_matrix(path, cells, ccres), weights, hvg, log_rna)
        ok = ~np.isnan(cell_r) & ~np.isnan(raw_cell)
        pval = wilcoxon(cell_r[ok], raw_cell[ok], alternative="greater").pvalue
        rows.append({"method": name, "mean_cell_r": np.nanmean(cell_r), "median_cell_r": np.nanmedian(cell_r),
                     "mean_gene_r": np.nanmean(gene_r), "frac_cells_improved": (cell_r[ok] > raw_cell[ok]).mean(),
                     "wilcoxon_p_vs_raw": pval})
        results.append((name, cell_r, pval))

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"), flush=True)

    # Hang's style at final print size: both panels together 3.5 in wide, 7-8 pt text
    apply_plot_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    rna_name = "scVI RNA" if args.rna and "scvi" in Path(args.rna).stem.lower() else "RNA"
    values = np.concatenate([raw_cell] + [r for _, r, _ in results])
    lo = min(0.0, np.floor(np.nanmin(values) * 20) / 20)            # below 0 only if (and as far as) the data needs
    hi = max(0.4, np.ceil(np.nanmax(values) * 10) / 10)
    ticks = np.round(np.arange(0, hi + 1e-9, 0.1), 1)
    fig = plt.figure(figsize=(1.75 * max(len(results), 2), 1.95))        # 3.5 in for two panels, as before
    gs = fig.add_gridspec(1, len(results), wspace=0.12)
    log_depth = np.log10(depth)
    for i, (name, cell_r, pval) in enumerate(results):
        ax = fig.add_subplot(gs[0, i])
        sc = ax.scatter(raw_cell, cell_r, c=log_depth, s=3, alpha=0.5, linewidths=0, cmap="viridis",
                        rasterized=True)
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.6, ls="--")
        p_text = "P < 10$^{-300}$" if pval == 0 else f"P = {pval:.1e}"   # underflows to 0 for thousands of cells
        ax.text(0.97, 0.04, p_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7)  # empty corner
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks, aspect="equal",
               title="UniCell (ours)" if name.startswith("UniCell") else KNN_LABELS.get(name, name),
               xlabel=f"r (raw, {rna_name})")
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        if i == 0:
            ax.set_ylabel(f"r (denoised, {rna_name})")
            ax.set_yticklabels([f"{t:g}" for t in ticks])
        else:
            ax.tick_params(labelleft=False)                              # same limits as the first panel
    fig.text(0, 0.99, "b", fontsize=10, fontweight="bold", ha="left", va="top")
    cax = ax.inset_axes([1.06, 0, 0.05, 1])                              # outside the last panel, its height
    cb = fig.colorbar(sc, cax=cax)
    cb.solids.set_alpha(1)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7, length=2, width=0.5)
    cb.set_ticks([t for t in (3.5, 4.0, 4.5, 5.0) if np.nanmin(log_depth) <= t <= np.nanmax(log_depth)])
    cb.set_label("log10 depth", fontsize=7, labelpad=2)

    if args.out:
        out = Path(args.out)
    else:
        out = data / (f"fig4b_{Path(args.rna).stem}.pdf" if args.rna else "fig4b.pdf")
    summary_path = out.with_name(f"{out.stem}_summary.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"[save] {save_figure(fig, out)} (+ .png)", flush=True)          # Hang's saver (closes the figure)
    summary.to_csv(summary_path, index=False)
    print(f"[save] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
