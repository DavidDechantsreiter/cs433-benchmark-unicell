"""Fig. 4 baseline: kNN-smoothing "denoising". Each cell's profile is replaced by the mean of its own binary profile
and those of its k - 1 nearest neighbours (k includes the cell itself). No model is trained, but the graph is built
on the evaluated cells themselves, so it is fitted on each dataset (mark it like the other fitted methods).

Graph (ATAC only; settings fixed before any result was seen):
  binarised cells x regions matrix over --regions (the scBasset run's regions.npy, i.e. the same regions scBasset saw)
  -> TF-IDF as Signac LSI method 1: log1p(x / rowsum * n_cells / colsum * 1e4)
  -> TruncatedSVD(50, randomized, n_iter 10, random_state 0)
  -> drop component 1 if |Pearson r(component 1, log10 depth)| > 0.5   (depth = ground truth's depth)
  -> L2-normalise rows -> cosine kNN (brute force, self excluded)

What gets smoothed (--smooth, one or both):
  ground-truth  the --ground-truth matrix X (cells x its var_names, e.g. Fig. 4a's 1,000 peaks or panel b's
                promoter cCREs)                                     -> <out-dir>/knn_k<k>.npz
  regions       the binarised graph matrix itself (all --regions)   -> <out-dir>/knn_k<k>_all.npz
Each output: X (cells x peaks, float32 in [0, 1]), obs_names, var_names, as denoise_scbasset.py, plus .meta.json.
Also <out-dir>/knn_graph.npz: neighbors (cells x max(k) - 1, nearest first), obs_names; for the blur check in
prepare_fig4c.py (which cells are averaged into which).

Cells are the --ground-truth obs_names, in that order. Region names are the h5ad's var index, or with
--var-reference the positional names of a reference h5ad (as zero_shot_extraction.py: HDMA / Buenrostro use the
mBDRC h5ad's cCRE names).

Run with .venv-baselines (4 threads is enough):
    python benchmark/reproduce/scbasset/fig4/denoise_knn.py \
        --input /mlbio_scratch/guohang/dataset/HDMA/processed/inhouse_encode4/HDMA-cell_by_cCRE.h5ad \
        --var-reference /mlbio_scratch/guohang/dataset/mBDRC/processed/inhouse_encode4/mBDRC-cell_by_cCRE.h5ad \
        --regions /mlbio_scratch/dechants/outputs/scbasset/srs/hdma/regions.npy \
        --ground-truth /mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2/ground_truth.npz \
        --ks 10 50 200 --smooth ground-truth \
        --out-dir /mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2
"""
import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise_scbasset import write_meta  # noqa: E402

SVD_COMPONENTS, SVD_N_ITER, SVD_SEED, DEPTH_CORR_THRESHOLD = 50, 10, 0, 0.5


def h5ad_index(path, axis):
    """obs or var names of an h5ad without loading X (works for every anndata string encoding)."""
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    names = np.asarray((a.obs_names if axis == "obs" else a.var_names).astype(str))
    a.file.close()
    return names


def read_binary(path, rows, cols, chunk=5000):
    """Binarised CSR of the h5ad's X[rows][:, cols] (X stored as CSR), read in chunks of sorted rows."""
    order = np.argsort(rows)
    rows_sorted = rows[order]
    with h5py.File(path, "r") as h:
        X = h["X"]
        if not isinstance(X, h5py.Group) or X.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError(f"{path}: X must be stored as a CSR matrix")
        n_vars = int(X.attrs["shape"][1])
        indptr = X["indptr"][:]
        parts = []
        for s in range(0, rows_sorted.size, chunk):
            r = rows_sorted[s:s + chunk]
            lo, hi = indptr[r[0]], indptr[r[-1] + 1]
            ptr = indptr[r[0]:r[-1] + 2] - lo
            block = sparse.csr_matrix((np.ones(hi - lo, np.float32), X["indices"][lo:hi], ptr),
                                      shape=(r[-1] - r[0] + 1, n_vars))
            sub = block[r - r[0]][:, cols].tocsr()
            sub.data[:] = 1.0                                   # binarise (stored values may be counts)
            parts.append(sub)
    return sparse.vstack(parts).tocsr()[np.argsort(order)]      # back to the requested row order


def tfidf_lsi(M, depth_log):
    """Signac LSI (method 1) -> SVD(50) -> drop a depth-driven first component -> L2-normalised rows."""
    from sklearn.decomposition import TruncatedSVD

    M = sparse.csr_matrix(M)
    rowsum = np.asarray(M.sum(axis=1)).ravel()
    colsum = np.asarray(M.sum(axis=0)).ravel()
    tf = sparse.diags(1.0 / np.maximum(rowsum, 1)) @ M          # this operation order is the one the reported
    T = (tf @ sparse.diags(M.shape[0] / np.maximum(colsum, 1))).tocsr()   # numbers used (near-tied neighbours)
    T.data = np.log1p(T.data * 1e4)
    comps = TruncatedSVD(n_components=SVD_COMPONENTS, algorithm="randomized", n_iter=SVD_N_ITER,
                         random_state=SVD_SEED).fit_transform(T)
    r1 = float(pearsonr(comps[:, 0], depth_log)[0])
    dropped = abs(r1) > DEPTH_CORR_THRESHOLD
    if dropped:
        comps = comps[:, 1:]
    return comps / np.linalg.norm(comps, axis=1, keepdims=True), r1, dropped


def smoothing_matrix(neighbors, k):
    """Row-stochastic W: row i averages cell i and its k - 1 nearest neighbours."""
    n = neighbors.shape[0]
    cols = np.concatenate([np.arange(n)[:, None], neighbors[:, :k - 1]], axis=1)
    return sparse.csr_matrix((np.full(n * k, 1.0 / k, dtype=np.float32), (np.repeat(np.arange(n), k), cols.ravel())),
                             shape=(n, n))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="cell x cCRE h5ad (X as CSR)")
    p.add_argument("--var-reference", help="h5ad whose var index names the --input's columns by position")
    p.add_argument("--regions", required=True, help=".npy of region names for the graph (scBasset's regions.npy)")
    p.add_argument("--ground-truth", required=True, help=".npz with obs_names, depth (and X, var_names)")
    p.add_argument("--ks", nargs="+", type=int, required=True, help="neighbourhood sizes, the cell itself included")
    p.add_argument("--smooth", nargs="+", choices=("ground-truth", "regions"), default=["ground-truth"])
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if min(args.ks) < 1:
        raise ValueError("k must be >= 1")

    gt = np.load(args.ground_truth, allow_pickle=False)
    cells = gt["obs_names"].astype(str)
    depth_log = np.log10(np.maximum(gt["depth"].astype(np.float64), 1))
    regions = np.load(args.regions, allow_pickle=True).astype(str)
    obs = h5ad_index(args.input, "obs")
    var = h5ad_index(args.var_reference or args.input, "var")
    with h5py.File(args.input, "r") as h:
        n_vars = int(h["X"].attrs["shape"][1])
    if var.size != n_vars:
        raise ValueError(f"{var.size} var names for {n_vars} columns")
    rows = pd_index(obs).get_indexer(cells)
    cols = pd_index(var).get_indexer(regions)
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError(f"{(rows < 0).sum()} cells / {(cols < 0).sum()} regions not in {args.input}")
    M = read_binary(args.input, rows, cols)
    print(f"[read] {len(cells):,} cells x {len(regions):,} regions, nnz {M.nnz:,} | {time.time() - t0:.0f}s", flush=True)

    t1 = time.time()
    comps, r1, dropped = tfidf_lsi(M, depth_log)
    from sklearn.neighbors import NearestNeighbors
    n_neighbors = max(max(args.ks) - 1, 1)
    neighbors = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute").fit(comps) \
        .kneighbors(return_distance=False).astype(np.int32)    # self excluded, nearest first
    graph = dict(svd_comp1_corr_log10depth=r1, svd_comp1_dropped=bool(dropped), n_components_used=int(comps.shape[1]),
                 graph_seconds=round(time.time() - t1))
    print(f"[graph] {graph}", flush=True)
    np.savez(out / "knn_graph.npz", neighbors=neighbors, obs_names=cells)

    settings = dict(tfidf="Signac LSI method 1: log1p(x / rowsum * n_cells / colsum * 1e4)",
                    svd=dict(n_components=SVD_COMPONENTS, algorithm="randomized", n_iter=SVD_N_ITER,
                             random_state=SVD_SEED),
                    depth_component_rule=f"drop component 1 if |r(comp1, log10 depth)| > {DEPTH_CORR_THRESHOLD}",
                    knn="cosine, brute force, on L2-normalised components; self excluded, then the cell is added",
                    smoothing="mean of the cell's own binary profile and its k - 1 nearest neighbours'")
    targets = []
    if "ground-truth" in args.smooth:
        targets.append(("", np.asarray(gt["X"], dtype=np.float32), gt["var_names"].astype(str)))
    if "regions" in args.smooth:
        targets.append(("_all", M, regions))
    for suffix, X, names in targets:
        for k in args.ks:
            W = smoothing_matrix(neighbors, k)
            Xs = W @ X
            Xs = np.asarray(Xs.toarray() if sparse.issparse(Xs) else Xs, dtype=np.float32)
            path = out / f"knn_k{k}{suffix}.npz"
            np.savez(path, X=Xs, obs_names=cells, var_names=names)
            write_meta(path, args, k=k, target="regions" if suffix else "ground-truth", n_cells=len(cells),
                       n_regions=len(names), n_graph_regions=len(regions), graph=graph, settings=settings,
                       seed=f"SVD random_state {SVD_SEED}; kNN deterministic")
            print(f"[save] k={k} {Xs.shape} mean {Xs.mean():.4f} -> {path}", flush=True)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


def pd_index(values):
    import pandas as pd

    return pd.Index(values)


if __name__ == "__main__":
    main()
