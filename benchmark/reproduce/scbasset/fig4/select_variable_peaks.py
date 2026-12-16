"""Fig. 4a step 1: pick the most variable peaks and save the raw ground truth. No labels are used.

Why not per-cell variance: for 0/1 data a peak's variance across cells is p(1-p), fully set by how
often it is open, so cell-level "highly variable peaks" carry no information (standard HVP flavors
pick rare noise or ~50%-open peaks). scATAC tools (e.g. ArchR) therefore measure variability
ACROSS CLUSTERS of similar cells instead:
  1. TF-IDF + LSI (truncated SVD, first component dropped: it tracks depth)
  2. k-means clustering of cells in LSI space (unsupervised)
  3. per cluster: fraction of cells with each peak open, normalized for cluster depth, log1p
  4. variable peaks = highest variance across clusters
Candidates are the scBasset model's trained regions; cells are the cells it embedded, so every
method is scored on the same matrix. The saved ground truth is the RAW binary matrix for the peaks.

python benchmark/reproduce/scbasset/fig4/select_variable_peaks.py \
    --input /mlbio_scratch/guohang/dataset/HDMA/processed/inhouse_encode4/HDMA-cell_by_cCRE.h5ad \
    --scbasset-dir /mlbio_scratch/dechants/outputs/scbasset/srs/hdma \
    --label-key cell_type_L2 \
    --out /mlbio_scratch/dechants/outputs/fig4/hdma_var_L2

Outputs in --out:
    ground_truth.npz       X (cells x peaks, binary uint8), obs_names, var_names, labels, depth
    variable_peaks.csv     selected peaks: variance across clusters, % cells open
    clusters.csv           cluster per cell (with label), for checking what the clusters capture
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

PROJECT_ROOT = Path(__file__).resolve().parents[4]          # .../UniCell
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def tfidf_lsi(X, n_comps, seed):
    """Signac-style TF-IDF then truncated SVD; drops the first component (correlates with depth)."""
    n_per_cell = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1)
    n_per_peak = np.maximum(np.asarray(X.sum(axis=0)).ravel(), 1)
    T = sparse.diags(1.0 / n_per_cell) @ X @ sparse.diags(X.shape[0] / n_per_peak)
    T = T.tocsr()
    T.data = np.log1p(T.data * 1e4)
    Z = TruncatedSVD(n_comps + 1, random_state=seed).fit_transform(T)[:, 1:]
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="cell x cCRE h5ad")
    p.add_argument("--scbasset-dir", required=True, help="folder with regions.npy and embeddings.npz")
    p.add_argument("--label-key", required=True, help="only used for the heatmap colour bar and the cluster check")
    p.add_argument("--var-reference", default=None,
                   help="h5ad whose var_names to use (column j = cCRE j), for inputs without chr:start-end names; "
                        "same var_reference_path as in the scBasset training YAML; only needed for the EpiAgent test sets")
    p.add_argument("--n-peaks", type=int, default=1000)
    p.add_argument("--n-clusters", type=int, default=20)
    p.add_argument("--n-comps", type=int, default=30, help="LSI components (after dropping the first)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- load, binarize, depth on the FULL vocabulary
    print(f"[load] {args.input}", flush=True)
    a = ad.read_h5ad(args.input)
    if args.var_reference:
        # exactly what scBasset training did for inputs without coordinate names
        from benchmark.reproduce.scbasset.zero_shot_extraction import attach_reference_coordinates
        a = attach_reference_coordinates(a, args.var_reference)
    X = a.X.tocsr() if sparse.issparse(a.X) else sparse.csr_matrix(a.X)
    X.data = np.ones_like(X.data, dtype=np.uint8)
    X.eliminate_zeros()
    depth = np.diff(X.indptr)                                   # open cCREs per cell (all 2.35M)

    # --- restrict to scBasset's cells and regions
    sb = Path(args.scbasset_dir)
    regions = np.load(sb / "regions.npy", allow_pickle=False)
    cells = np.load(sb / "embeddings.npz")["obs_names"]
    col = pd.Index(a.var_names.astype(str)).get_indexer(regions)
    row = pd.Index(a.obs_names).get_indexer(cells)
    if (col < 0).any() or (row < 0).any():
        raise ValueError(f"{(col < 0).sum()} regions / {(row < 0).sum()} cells of the scBasset model not in input"
                         + (" (feature names differ: pass --var-reference, see var_reference_path in the training YAML)"
                            if (col < 0).all() else ""))
    X, depth = X[row][:, col].tocsr().astype(np.float32), depth[row]
    labels = a.obs[args.label_key].astype(str).values[row]
    del a
    print(f"[subset] {X.shape[0]:,} cells x {X.shape[1]:,} scBasset regions", flush=True)

    # --- unsupervised clusters
    Z = tfidf_lsi(X, args.n_comps, args.seed)
    cl = KMeans(args.n_clusters, n_init=4, random_state=args.seed).fit_predict(Z)
    pd.DataFrame({"cluster": cl, "label": labels}, index=cells).to_csv(out / "clusters.csv")
    sizes = np.bincount(cl, minlength=args.n_clusters)
    print(f"[clusters] {args.n_clusters} clusters, sizes min/median/max {sizes.min()}/{int(np.median(sizes))}/{sizes.max()}",
          flush=True)
    top_label = pd.crosstab(cl, labels).apply(lambda r: f"{r.idxmax()} ({r.max() / r.sum():.0%})", axis=1)
    print("[clusters] dominant label per cluster: " + ", ".join(f"{c}:{v}" for c, v in top_label.items()), flush=True)

    # --- variance across clusters of depth-normalized cluster accessibility
    C = np.vstack([np.asarray(X[cl == c].mean(axis=0)).ravel() for c in range(args.n_clusters)])
    C = C / C.sum(axis=1, keepdims=True) * C.sum(axis=1).mean()        # equalize cluster depth
    var = np.log1p(C * 1e2).var(axis=0)
    order = np.argsort(-var)[:args.n_peaks]
    peaks = regions[order].astype(str)
    frac_open = np.asarray(X[:, order].mean(axis=0)).ravel()
    pd.DataFrame({"variance_across_clusters": var[order], "frac_open": frac_open}, index=peaks).to_csv(
        out / "variable_peaks.csv")
    q = np.quantile(frac_open, [0, 0.25, 0.5, 0.75, 1]).round(3).tolist()
    print(f"[peaks] {len(peaks)} variable peaks | % cells open (min/25/50/75/max): {q}", flush=True)

    gt = X[:, order]
    np.savez(out / "ground_truth.npz",
             X=np.asarray(gt.todense(), dtype=np.uint8),
             obs_names=np.asarray(cells, dtype=str),
             var_names=peaks,
             labels=np.asarray(labels, dtype=str),
             depth=depth.astype(np.int64))
    print(f"[save] {len(peaks)} peaks x {len(cells):,} cells -> {out}", flush=True)


if __name__ == "__main__":
    main()