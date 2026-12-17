"""Fig. 4c (scBasset paper), PBMC10k: compute the metrics for raw and every denoised method -> one CSV.

Cells and regions: the scBasset run's 9,627 cells (embeddings.npz obs_names) and 62,055 regions (regions.npy),
in that order, for every method. Raw = the binarised --atac matrix restricted to them.

Left, on cells x all 62,055 regions (--all-regions NAME=path.npz):
  asw              cell-type silhouette, distance = 1 - Pearson r between cells, annotated RNA cell types,
                   rescaled (s + 1) / 2, all cells
  neighbour_score  PCA(50) -> Euclidean kNN (self excluded) vs kNN on the scVI RNA latent (rna_scvi_latent.npz);
                   mean fraction of shared neighbours per cell, for each k in --ks
Right, on the panel-b promoter cCREs (--promoters NAME=path.npz), with plot_fig4b.py's functions:
  per_cell_r, per_gene_r   promoter gene scores vs RNA over the HVGs, against raw counts and scVI RNA
  A promoters file that holds UniCell logits (calibration full) is also scored with calibration global,
  recomputed from those logits; its calibration column reads "global (recomputed)".

Also, on the same per-cell values:
  asw_per_type     the per-cell silhouettes averaged within each cell type, then over types (every type counts
                   once; the cell average above is dominated by the large types)
  ci95_lo/ci95_hi  percentile bootstrap (--bootstrap resamples, seed 0) of every row: cells are resampled for the
                   per-cell values (silhouette, neighbour fraction, per-cell r), genes for per_gene_r; the per-cell
                   values are computed once on all cells and then resampled (the CIs do not include the
                   uncertainty of refitting PCA / kNN)
  <stem>_paired.csv      --reference (UniCell) minus every other method, per metric: difference, paired bootstrap
                         95% CI (same resamples), two-sided Wilcoxon signed-rank P over cells (genes for
                         per_gene_r; none for asw_per_type), share of cells where the reference is higher
  <stem>_asw_per_type.csv  per cell type: n and the mean silhouette of every method; with --knn-graph
                         (knn_graph.npz from denoise_knn.py) also the share of each cell's k - 1 averaged
                         neighbours with the same label for each k in --blur-ks ("blurred" when below 0.5)
  <stem>_table.csv       one row per method / calibration, "value [ci95_lo, ci95_hi]" per metric
  <stem>_per_cell.npz    the per-cell (per-gene) values behind all of the above

Output: --out CSV with columns method, metric, k, rna_ref, calibration, n_cells, value, ci95_lo, ci95_hi, plus
<out>.meta.json (command line, arguments, git commit). Plot it with plot_fig4c.py.

Run with .venv-baselines:
    python benchmark/reproduce/scbasset/fig4/prepare_fig4c.py \
        --data-dir /mlbio_scratch/dechants/outputs/fig4/b/pbmc10k \
        --scbasset-dir /mlbio_scratch/dechants/outputs/scbasset/srs/pbmc10k \
        --atac /mlbio_scratch/guohang/dataset/pbmc10k_multiome/pbmc10k_atac_encode4.h5ad \
        --rna-labels /mlbio_scratch/guohang/dataset/pbmc10k_multiome/pbmc10k_multiome_annotated_rna.h5ad \
        --all-regions scBasset=.../fig4/c/pbmc10k/scbasset_denoised_all.npz \
                      PeakVI=.../peakvi/srs/pbmc10k/peakvi_denoised_all.npz \
                      UniCell=.../fig4/c/pbmc10k/unicell_denoised_all.npz \
        --promoters scBasset=.../fig4/b/pbmc10k/scbasset_denoised.npz \
                    PeakVI=.../peakvi/srs/pbmc10k/peakvi_denoised.npz \
                    UniCell=.../fig4/b/pbmc10k/unicell_denoised.npz \
        --out /mlbio_scratch/dechants/outputs/fig4/c/pbmc10k/fig4c_metrics.csv
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_fig4b import correlations, load_matrix, normalize_total  # noqa: E402

SEED = 0
PCA_COMPONENTS = 50
COLUMNS = ["method", "metric", "k", "rna_ref", "calibration", "n_cells", "value", "ci95_lo", "ci95_hi"]
BLUR_SHARE = 0.5


def load_raw(h5ad, cells, regions):
    import anndata as ad

    adata = ad.read_h5ad(h5ad)
    rows, cols = adata.obs_names.get_indexer(cells), adata.var_names.get_indexer(regions)
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError(f"{h5ad}: {(rows < 0).sum()} cells / {(cols < 0).sum()} regions missing")
    X = sparse.csr_matrix(adata.X)[rows][:, cols]
    X.data[:] = 1
    return X.astype(np.float32).toarray()


def asw(X, labels):
    """Cell-type silhouette on 1 - Pearson r between cells, rescaled to [0, 1]."""
    return float(np.mean(silhouettes(X, labels)))


def silhouettes(X, labels):
    """Per-cell silhouette on 1 - Pearson r between cells, each rescaled to [0, 1] (mean = asw)."""
    import torch
    from sklearn.metrics import silhouette_samples

    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 8 * 2**30 else "cpu"
    Z = torch.tensor(X, dtype=torch.float32, device=device)
    Z.sub_(Z.mean(dim=1, keepdim=True)).div_(Z.norm(dim=1, keepdim=True))
    D = (1.0 - Z @ Z.T).clamp_(min=0.0).cpu().numpy()
    constant = int(np.isnan(D).all(axis=1).sum())
    if constant:      # a constant profile has no Pearson r: treat it as uncorrelated (never happens on the real data)
        print(f"[warn] {constant} cells with a constant profile: distance 1 to every other cell", flush=True)
        D = np.nan_to_num(D, nan=1.0)
    np.fill_diagonal(D, 0.0)
    return (silhouette_samples(D, labels, metric="precomputed") + 1) / 2


def knn(emb, k):
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k).fit(emb).kneighbors(return_distance=False)   # self excluded


def neighbour_score(atac_idx, rna_idx, k):
    """Mean over cells of the fraction of a cell's k ATAC neighbours that are also among its k RNA neighbours."""
    return float(np.mean(neighbour_fractions(atac_idx, rna_idx, k)))


def neighbour_fractions(atac_idx, rna_idx, k):
    return np.array([np.intersect1d(a[:k], r[:k]).size / k for a, r in zip(atac_idx, rna_idx)])


def type_means(values, codes, n_types):
    """Mean of values within each type code (NaN for a type with no cells)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(codes, weights=values, minlength=n_types) / np.bincount(codes, minlength=n_types)


def bootstrap_stats(values, resamples, statistic):
    """statistic(values[idx]) for each resample (row of index arrays)."""
    return np.array([statistic(values[idx]) for idx in resamples])


def recompute_global(path, cells, ccres):
    """UniCell P(open) with calibration global, from a file's saved logits (formula of denoise_unicell.py)."""
    z = np.load(path, allow_pickle=False)
    rows = pd.Index(z["obs_names"].astype(str)).get_indexer(cells)
    cols = pd.Index(z["var_names"].astype(str)).get_indexer(ccres)
    corrected = z["logits"][rows][:, cols] - z["ccre_offset"][cols][None, :] - float(np.median(z["cell_constant"]))
    return (1.0 / (1.0 + np.exp(-corrected))).astype(np.float32)


def calibration_of(path):
    with np.load(path, allow_pickle=False) as z:
        return (str(z["calibration"]) if "calibration" in z.files else ""), "logits" in z.files


def write_meta(out, args, **fields):
    def git(*cmd):      # None where git is not installed (e.g. the Docker image), so the output is still written
        try:
            return subprocess.run(["git", *cmd], cwd=Path(__file__).resolve().parent, capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            return None

    status = git("status", "--porcelain")

    meta = {"argv": sys.argv, "args": vars(args), **fields, "git_commit": git("rev-parse", "HEAD"),
            "git_uncommitted_changes": None if status is None else bool(status), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = Path(out).with_suffix(".meta.json")
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"[meta] {path}", flush=True)


def specs(items):
    return [tuple(s.split("=", 1)) for s in items or []]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="panel-b folder (prepare_fig4b.py, rna_scvi*.npz)")
    p.add_argument("--scbasset-dir", required=True, help="scBasset run: embeddings.npz (cells), regions.npy")
    p.add_argument("--atac", required=True, help="cell x cCRE h5ad; raw = its binarised X")
    p.add_argument("--rna-labels", required=True, help="annotated RNA h5ad with the cell-type column")
    p.add_argument("--label-key", default="cell_type")
    p.add_argument("--all-regions", nargs="+", required=True, help="NAME=path.npz over all regions (left)")
    p.add_argument("--promoters", nargs="+", required=True, help="NAME=path.npz over the promoter cCREs (right)")
    p.add_argument("--ks", nargs="+", type=int, default=[10, 50, 100])
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the 95%% CIs (seed 0)")
    p.add_argument("--reference", default="UniCell", help="method compared with every other one in _paired.csv")
    p.add_argument("--knn-graph", help="knn_graph.npz of denoise_knn.py, for the per-type blur check")
    p.add_argument("--blur-ks", nargs="+", type=int, default=[50, 200], help="neighbourhood sizes for the blur check")
    p.add_argument("--out", required=True, help="output CSV")
    args = p.parse_args()
    import anndata as ad
    from sklearn.decomposition import PCA

    data, sb = Path(args.data_dir), Path(args.scbasset_dir)
    cells = np.load(sb / "embeddings.npz")["obs_names"].astype(str)
    regions = np.load(sb / "regions.npy").astype(str)
    labels = ad.read_h5ad(args.rna_labels, backed="r").obs[args.label_key].astype(str).reindex(cells)
    if labels.isna().any():
        raise ValueError(f"{labels.isna().sum()} cells have no {args.label_key}")
    labels = labels.to_numpy()
    latent = load_matrix_rows(data / "rna_scvi_latent.npz", "latent", cells)
    rna_idx = knn(latent, max(args.ks))
    print(f"[setup] {len(cells):,} cells x {len(regions):,} regions | {len(np.unique(labels))} cell types", flush=True)

    type_names, codes = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(SEED)
    cell_resamples = rng.integers(0, len(cells), size=(args.bootstrap, len(cells)))
    rows, times, per_cell = [], {}, {}
    left_methods = []
    for name, path in [("raw", None)] + specs(args.all_regions):
        t0 = time.time()
        X = load_raw(args.atac, cells, regions) if path is None else load_matrix(path, cells, regions)
        calibration = "" if path is None else calibration_of(path)[0]
        sil = silhouettes(X, labels)
        per_cell[(name, "asw", None, None)] = sil
        left_methods.append(name)
        rows.append(dict(method=name, metric="asw", calibration=calibration, n_cells=len(cells), value=float(sil.mean())))
        rows.append(dict(method=name, metric="asw_per_type", calibration=calibration, n_cells=len(cells),
                         value=float(np.nanmean(type_means(sil, codes, len(type_names))))))
        pcs = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED).fit_transform(X)
        del X
        atac_idx = knn(pcs, max(args.ks))
        for k in args.ks:
            frac = neighbour_fractions(atac_idx, rna_idx, k)
            per_cell[(name, "neighbour_score", k, None)] = frac
            rows.append(dict(method=name, metric="neighbour_score", k=k, calibration=calibration, n_cells=len(cells),
                             value=float(frac.mean())))
        times[f"left {name}"] = round(time.time() - t0)
        print(f"[left] {name} {calibration}: asw {rows[-len(args.ks) - 2]['value']:.3f} "
              f"(per type {rows[-len(args.ks) - 1]['value']:.3f}) | neighbour score " +
              " ".join(f"k{r['k']}={r['value']:.3f}" for r in rows[-len(args.ks):]) + f" | {times[f'left {name}']}s",
              flush=True)

    t0 = time.time()
    gt = np.load(data / "ground_truth.npz", allow_pickle=False)
    pcells, ccres = gt["obs_names"].astype(str), gt["var_names"].astype(str)
    weights = sparse.load_npz(data / "promoter_weights.npz").tocsr()
    genes = pd.read_csv(data / "genes.tsv", sep="\t")
    hvg = genes["hvg"].to_numpy(bool)
    rna = {"raw": sparse.load_npz(data / "rna_counts.npz").tocsr()[:, hvg].toarray(),
           "scvi": load_matrix(data / "rna_scvi.npz", pcells, genes["gene_id"].astype(str).to_numpy()[hvg])}
    log_rna = {ref: np.log2(normalize_total(x.astype(np.float64)) + 1) for ref, x in rna.items()}
    entries = [("raw", "", lambda: np.asarray(gt["X"], dtype=np.float32))]
    for name, path in specs(args.promoters):
        calibration, has_logits = calibration_of(path)
        entries.append((name, calibration, lambda p=path: load_matrix(p, pcells, ccres)))
        if has_logits and calibration != "global":
            entries.append((name, "global (recomputed)", lambda p=path: recompute_global(p, pcells, ccres)))
    right_keys = []
    for name, calibration, get in entries:
        values = get()
        right_keys.append((name, calibration))
        for ref in log_rna:
            cell_r, gene_r = correlations(values, weights, hvg, log_rna[ref])
            for metric, r in (("per_cell_r", cell_r), ("per_gene_r", gene_r)):
                per_cell[(name, metric, None, ref, calibration)] = r
                rows.append(dict(method=name, metric=metric, rna_ref=ref, calibration=calibration,
                                 n_cells=len(pcells), value=float(np.nanmean(r))))
        print(f"[right] {name} {calibration}: " + " ".join(f"{r['metric']}/{r['rna_ref']}={r['value']:.3f}"
                                                         for r in rows[-4:]), flush=True)
    times["right"] = round(time.time() - t0)
    if not (pcells == cells).all():
        raise ValueError("panel-b cells differ from the scBasset cells (needed for per-cell bootstraps)")

    t0 = time.time()
    gene_resamples = np.random.default_rng(SEED + 1).integers(0, int(hvg.sum()), size=(args.bootstrap, int(hvg.sum())))
    macro = lambda v, idx: np.nanmean(type_means(v[idx], codes[idx], len(type_names)))  # noqa: E731

    def unit_values(row):
        """(values, resamples, statistic) behind a CSV row."""
        if row["metric"] in ("asw", "asw_per_type"):
            v = per_cell[(row["method"], "asw", None, None)]
            if row["metric"] == "asw_per_type":
                return v, cell_resamples, None
            return v, cell_resamples, np.nanmean
        if row["metric"] == "neighbour_score":
            return per_cell[(row["method"], "neighbour_score", row["k"], None)], cell_resamples, np.nanmean
        v = per_cell[(row["method"], row["metric"], None, row["rna_ref"], row["calibration"])]
        return v, (gene_resamples if row["metric"] == "per_gene_r" else cell_resamples), np.nanmean

    for row in rows:
        v, res, stat = unit_values(row)
        boots = np.array([macro(v, idx) for idx in res]) if stat is None else bootstrap_stats(v, res, stat)
        row["ci95_lo"], row["ci95_hi"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))

    # paired comparison: the reference method (preferring its global calibration) minus every other method
    def pick(name, metric, k, ref):
        cands = [r for r in rows if r["method"] == name and r["metric"] == metric and r.get("k") == k
                 and r.get("rna_ref") == ref]
        order = {"global": 0, "global (recomputed)": 1}
        return sorted(cands, key=lambda r: order.get(r["calibration"], 2))[0] if cands else None

    paired = []
    metric_keys = sorted({(r["metric"], r.get("k"), r.get("rna_ref")) for r in rows}, key=str)
    for metric, k, ref in metric_keys:
        reference = pick(args.reference, metric, k, ref)
        if reference is None:
            continue
        for other in sorted({r["method"] for r in rows if r["method"] != args.reference}):
            row = pick(other, metric, k, ref)
            if row is None:
                continue
            a, res, stat = unit_values(reference)
            b = unit_values(row)[0]
            if stat is None:                                   # asw_per_type: difference of macro means
                diffs = np.array([macro(a, idx) - macro(b, idx) for idx in res])
                p_value, higher = np.nan, np.nan
            else:
                ok = ~np.isnan(a) & ~np.isnan(b)
                diffs = bootstrap_stats(np.where(ok, a - b, np.nan), res, np.nanmean)
                p_value = float(wilcoxon(a[ok], b[ok]).pvalue)
                higher = float((a[ok] > b[ok]).mean())
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            paired.append(dict(metric=metric, k=k, rna_ref=ref, reference=args.reference,
                               reference_calibration=reference["calibration"], method=other,
                               method_calibration=row["calibration"], reference_value=reference["value"],
                               method_value=row["value"], difference=reference["value"] - row["value"],
                               diff_ci95_lo=float(lo), diff_ci95_hi=float(hi), wilcoxon_two_sided_p=p_value,
                               share_reference_higher=higher,
                               unit="genes" if metric == "per_gene_r" else "cells"))

    # per cell type: n, mean silhouette per method, and (with --knn-graph) who is averaged into whom
    per_type = pd.DataFrame({"type": type_names, "n": np.bincount(codes, minlength=len(type_names))})
    for name in left_methods:
        per_type[f"asw_{name}"] = type_means(per_cell[(name, "asw", None, None)], codes, len(type_names))
    blur = {}
    if args.knn_graph:
        g = np.load(args.knn_graph, allow_pickle=False)
        if not (g["obs_names"].astype(str) == cells).all():
            raise ValueError(f"{args.knn_graph}: cells differ from the scBasset cells")
        neighbors = g["neighbors"]
        for k in args.blur_ks:
            nb = labels[neighbors[:, :k - 1]]
            share = (nb == labels[:, None]).mean(axis=1)
            per_type[f"same_type_share_k{k}"] = type_means(share, codes, len(type_names))
            per_type[f"blurred_k{k}"] = per_type[f"same_type_share_k{k}"] < BLUR_SHARE
            blur[k] = per_type.loc[per_type[f"blurred_k{k}"], "type"].tolist()
    per_type = per_type.sort_values("n").reset_index(drop=True)
    times["statistics"] = round(time.time() - t0)

    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["k"] = df["k"].astype("Int64")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame(paired).to_csv(out.with_name(f"{out.stem}_paired.csv"), index=False)
    per_type.to_csv(out.with_name(f"{out.stem}_asw_per_type.csv"), index=False)
    table = df.assign(column=[m if pd.isna(k) and pd.isna(r) else f"{m}_k{k}" if not pd.isna(k) else f"{m}_{r}RNA"
                              for m, k, r in zip(df.metric, df.k, df.rna_ref)],
                      cell=[f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(df.value, df.ci95_lo, df.ci95_hi)])
    table = table.pivot_table(index=["method", "calibration"], columns="column", values="cell", aggfunc="first",
                              dropna=False).reset_index()
    table.to_csv(out.with_name(f"{out.stem}_table.csv"), index=False)
    np.savez_compressed(out.with_name(f"{out.stem}_per_cell.npz"), cell_names=cells, cell_types=labels,
                        **{"|".join("" if x is None else str(x) for x in key): v for key, v in per_cell.items()})
    write_meta(out, args, seed=SEED, pca_components=PCA_COMPONENTS, n_cells=len(cells), n_regions=len(regions),
               bootstrap=dict(n=args.bootstrap, seed=SEED, gene_seed=SEED + 1, interval="percentile 2.5-97.5",
                              note="per-cell values computed once on all cells, then resampled"),
               blur=dict(ks=args.blur_ks, threshold=BLUR_SHARE, blurred_types=blur) if blur else None,
               runtime_s=times)
    print(f"[save] {out} ({len(df)} rows) + _paired.csv, _asw_per_type.csv, _table.csv, _per_cell.npz", flush=True)


def load_matrix_rows(path, key, cells):
    z = np.load(path, allow_pickle=False)
    rows = pd.Index(z["obs_names"].astype(str)).get_indexer(cells)
    if (rows < 0).any():
        raise ValueError(f"{path}: {(rows < 0).sum()} cells missing")
    return np.asarray(z[key][rows], dtype=np.float32)


if __name__ == "__main__":
    main()
