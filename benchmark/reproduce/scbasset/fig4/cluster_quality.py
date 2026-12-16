"""Fig. 4a: how well does each matrix's hierarchical clustering of CELLS recover the cell types? (metrics only;
plot_dendrogram_purity.py draws the figure from the summary CSVs)

Same clustering as plot_fig4a.py (average linkage, euclidean, optional per-peak z-score clipped to +-Z_CLIP),
on cells every matrix has. Metrics:
  dendrogram_purity  threshold-free: mean over same-label cell pairs of the label purity of their smallest
                     common subtree (Heller & Ghahramani 2005). 1 = every type is its own subtree
  ari, nmi           tree cut into k = number of cell types, against the labels
  ari_k_range        mean ARI over cuts k in --k-range (robustness to the cut; per-k values in _ari_vs_k.csv)
Evaluated on --n-seeds stratified samples drawn like the figure (seed 0 = the plotted cells) and once on
all shared cells. Raw (the ground truth) is included as a baseline.

    python cluster_quality.py \
        --ground-truth /mlbio_scratch/dechants/outputs/fig4/a/buenrostro_var/ground_truth.npz \
        --denoised scBasset=/.../scbasset_denoised.npz "UniCell MAE"=/.../unicell_denoised.npz \
        --out-dir /mlbio_scratch/dechants/outputs/fig4/a
Writes <prefix>_summary.csv (mean, sd per method), _per_sample.csv and _ari_vs_k.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_fig4a import Z_CLIP, load, sample_cells  # noqa: E402

METRICS = ["dendrogram_purity", "ari", "nmi", "ari_k_range"]


def dendrogram_purity(Z, labels):
    """Exact: each merge node v with children a, b is the LCA of ca[l] * cb[l] same-label pairs of label l,
    each with purity (ca[l] + cb[l]) / |v|."""
    n = len(labels)
    _, y = np.unique(labels, return_inverse=True)
    counts = np.zeros((2 * n - 1, y.max() + 1))
    counts[np.arange(n), y] = 1
    total = 0.0
    for i, (a, b, _, size) in enumerate(Z):
        ca, cb = counts[int(a)], counts[int(b)]
        counts[n + i] = ca + cb
        total += float((ca * cb * (ca + cb)).sum()) / size
    n_l = counts[:n].sum(axis=0)
    return total / float((n_l * (n_l - 1) / 2).sum())


def preprocess(v, zscore):
    v = v.astype(np.float64)
    if zscore:
        v = np.clip((v - v.mean(axis=0)) / (v.std(axis=0) + 1e-9), -Z_CLIP, Z_CLIP)
    return v                       # the figure's per-panel min-max is affine: same tree, so it is skipped


def evaluate(v, labels, k_range):
    Z = linkage(v, method="average", metric="euclidean")
    k = len(np.unique(labels))
    cut = fcluster(Z, k, criterion="maxclust")
    aris = {kk: adjusted_rand_score(labels, fcluster(Z, kk, criterion="maxclust")) for kk in k_range}
    return {
        "dendrogram_purity": dendrogram_purity(Z, labels),
        "ari": adjusted_rand_score(labels, cut),
        "nmi": normalized_mutual_info_score(labels, cut),
        "ari_k_range": float(np.mean(list(aris.values()))),
        "k": k,
    }, aris


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground-truth", required=True)
    p.add_argument("--denoised", nargs="+", required=True, help='NAME=path.npz')
    p.add_argument("--no-zscore", dest="zscore", action="store_false",
                   help="cluster the values as they are (default: per-peak z-score, as in fig4a_zscore)")
    p.add_argument("--n-cells", type=int, default=200)
    p.add_argument("--max-types", type=int, default=10)
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--k-range", default="5-15", help="cuts for ari_k_range and _ari_vs_k.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix", default="cluster_quality")
    args = p.parse_args()
    lo, hi = map(int, args.k_range.split("-"))
    k_range = range(lo, hi + 1)

    z = np.load(args.ground_truth, allow_pickle=False)
    raw = load(args.ground_truth)
    labels = z["labels"].astype(str)
    matrices = [("Raw", raw)]
    for spec in args.denoised:
        name, path = spec.split("=", 1)
        m = load(path)
        missing = raw.columns.difference(m.columns)
        if len(missing):
            raise ValueError(f"{name}: missing {len(missing)} ground-truth peaks")
        matrices.append((name, m))

    available = np.ones(len(raw), dtype=bool)
    for _, m in matrices[1:]:
        available &= raw.index.isin(m.index)
    shared = np.flatnonzero(available)
    print(f"[cells] {shared.size:,} of {len(raw):,} cells in all matrices | "
          f"{'z-scored' if args.zscore else 'not z-scored'}", flush=True)

    samples = [("sampled", seed, sample_cells(labels, available, args.n_cells, args.max_types, seed)[0])
               for seed in range(args.n_seeds)]
    samples.append(("all", -1, shared))
    rows, curve_rows = [], []
    for kind, seed, idx in samples:
        cells = raw.index[idx]
        for name, m in matrices:
            v = preprocess(m.loc[cells, raw.columns].values, args.zscore)
            metrics, aris = evaluate(v, labels[idx], k_range)
            rows.append({"cells": kind, "seed": seed, "n_cells": idx.size, "method": name, **metrics})
            curve_rows += [{"cells": kind, "seed": seed, "method": name, "k": kk, "ari": a} for kk, a in aris.items()]
        if kind == "all" or seed % 5 == 4:
            print(f"[eval] {kind} seed {seed} done", flush=True)

    per = pd.DataFrame(rows)
    curves = pd.DataFrame(curve_rows)
    keys = METRICS
    summary = (per.groupby(["cells", "method"], sort=False)
               .agg(**{f"{k}_{s}": (k, s) for k in keys for s in ("mean", "std")}, k=("k", "first"),
                    n_cells=("n_cells", "first"), n_samples=("seed", "size"))
               .rename(columns=lambda c: c.replace("_std", "_sd")).reset_index())

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / f"{args.prefix}_per_sample.csv", index=False)
    curves.to_csv(out / f"{args.prefix}_ari_vs_k.csv", index=False)
    summary.to_csv(out / f"{args.prefix}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(summary[["cells", "method"] + [f"{k}_mean" for k in keys]].to_string(index=False))
    print(f"[save] {out / (args.prefix + '_summary.csv')}, _per_sample.csv, _ari_vs_k.csv")


if __name__ == "__main__":
    main()
