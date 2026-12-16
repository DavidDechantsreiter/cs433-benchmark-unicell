"""Fig. 4b step 1: genes, promoter cCREs and RNA for PBMC10k, using zero_shot_a2r functions.

Gene accessibility score = mean over the cCREs within TSS +- 2 kb of the gene (scBasset's definition, as in
zero_shot_a2r.promoter_weights). Promoter cCREs are restricted to the regions the PBMC10k scBasset model was
trained on, so every method (raw, scBasset, UniCell) is scored on the same cCREs and scBasset never extrapolates.
Cells = the scBasset model's cells that also have RNA.

    python benchmark/reproduce/scbasset/fig4/prepare_fig4b.py \
        --atac /mlbio_scratch/guohang/dataset/pbmc10k_multiome/pbmc10k_atac_encode4.h5ad \
        --rna-h5 /mlbio_scratch/guohang/dataset/pbmc10k_multiome/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5 \
        --gtf /mlbio_scratch/dechants/genomes/annotation/gencode.v32.annotation.gtf.gz \
        --scbasset-dir /mlbio_scratch/dechants/outputs/scbasset/srs/pbmc10k \
        --label-key cell_type \
        --out /mlbio_scratch/dechants/outputs/fig4/b/pbmc10k

Outputs in --out:
    ground_truth.npz        raw binary cells x promoter cCREs (X, obs_names, var_names, labels, depth): the peak list
                            for denoise_scbasset.py / denoise_unicell.py
    promoter_weights.npz    sparse genes x promoter cCREs (columns in ground_truth var_names order), rows = genes.tsv
    genes.tsv               gene_id, gene_name, chrom, tss, strand, hvg, n_promoter_ccres
    rna_counts.npz          sparse cells x genes RNA counts (rows = ground_truth obs_names, columns = genes.tsv)
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMOTER_WINDOW_BP = 2000      # promoter_window_bp
NUM_HVG = 2000                 # num_hvg (seurat_v3 on raw counts)
KEEP_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]   # as in zero_shot_a2r.py

# ------------------ functions copied from zero_shot_a2r.py (to avoid import issues) ------------------
def promoter_weights(genes, chrom, start, end, window):
    import scipy.sparse as sp

    rows, cols = [], []
    for name, group in genes.groupby("chrom", sort=False):
        index = np.flatnonzero(chrom == name)
        index = index[np.argsort(start[index], kind="stable")]
        starts, ends = start[index], end[index]
        max_len = int((ends - starts).max())
        for gene_row, tss in zip(group.index.to_numpy(), group["tss"].to_numpy()):
            lo = np.searchsorted(starts, tss - window - max_len, side="left")
            hi = np.searchsorted(starts, tss + window + 1, side="left")
            hit = np.arange(lo, hi)[ends[lo:hi] > tss - window]
            rows.append(np.full(hit.size, gene_row))
            cols.append(index[hit])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    counts = np.bincount(rows, minlength=len(genes))
    weights = sp.csr_matrix(((1.0 / counts[rows]).astype(np.float32), (rows, cols)), shape=(len(genes), chrom.size))
    return weights, counts

def read_gene_table(gtf_path, feature_ids):
    import pandas as pd

    rows = []
    with gzip.open(gtf_path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[2] != "gene" or fields[0] not in KEEP_CHROMS:
                continue
            gene_id = fields[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]
            gene_name = fields[8].split('gene_name "', 1)[1].split('"', 1)[0]
            rows.append((gene_id, gene_name, fields[0], int(fields[3]) - 1, int(fields[4]), fields[6]))
    genes = pd.DataFrame(rows, columns=["gene_id", "gene_name", "chrom", "start", "end", "strand"]).drop_duplicates("gene_id")
    genes = genes[genes["gene_id"].isin(set(feature_ids))].reset_index(drop=True)
    genes["tss"] = np.where(genes["strand"] == "+", genes["start"], genes["end"] - 1)
    return genes

def read_rna_counts(h5_path, barcodes):
    import h5py
    import pandas as pd
    import scipy.sparse as sp

    with h5py.File(h5_path, "r") as handle:
        group = handle["matrix"]
        matrix = sp.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=tuple(group["shape"][:])).T.tocsr()
        all_barcodes = group["barcodes"][:].astype(str)
        feature_ids = group["features/id"][:].astype(str)
        expression = group["features/feature_type"][:].astype(str) == "Gene Expression"
    found = np.isin(barcodes, all_barcodes)
    position = pd.Series(np.arange(all_barcodes.size), index=all_barcodes)
    return matrix[position.loc[barcodes[found]].to_numpy()][:, expression], feature_ids[expression], found

# ------------------ main ------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atac", required=True, help="cell x cCRE h5ad (ENCODE4 vocabulary)")
    p.add_argument("--rna-h5", required=True, help="10x filtered_feature_bc_matrix.h5 of the same cells")
    p.add_argument("--gtf", required=True, help="GENCODE v32 annotation (.gtf.gz)")
    p.add_argument("--scbasset-dir", required=True, help="PBMC10k scBasset folder with regions.csv, embeddings.npz")
    p.add_argument("--label-key", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- cells: scBasset model cells that are in the ATAC file and have RNA
    sb = Path(args.scbasset_dir)
    regions = pd.read_csv(sb / "regions.csv", index_col=0)              # chrom, chromStart, chromEnd
    model_cells = np.load(sb / "embeddings.npz")["obs_names"].astype(str)
    print(f"[load] {args.atac}", flush=True)
    a = ad.read_h5ad(args.atac)
    row = pd.Index(a.obs_names.astype(str)).get_indexer(model_cells)
    if (row < 0).any():
        raise ValueError(f"{(row < 0).sum()} scBasset model cells not in --atac")
    rna_counts, feature_ids, found = read_rna_counts(args.rna_h5, model_cells)
    cells, row = model_cells[found], row[found]
    print(f"[cells] {len(model_cells):,} scBasset cells, {found.sum():,} with RNA", flush=True)

    # --- raw ATAC (binarized: drop stored zeros first, then set to 1), depth over the full vocabulary
    X = a.X.tocsr() if sparse.issparse(a.X) else sparse.csr_matrix(a.X)
    X = X[row].tocsr()
    X.eliminate_zeros()
    X.data = np.ones_like(X.data, dtype=np.uint8)
    depth = np.diff(X.indptr)
    labels = a.obs[args.label_key].astype(str).values[row]

    # --- genes (GENCODE reader: chr1-22 + X, genes present in the RNA features), HVG flag on raw counts
    genes = read_gene_table(args.gtf, feature_ids)
    position = {g: i for i, g in enumerate(feature_ids)}
    gene_counts = rna_counts[:, [position[g] for g in genes["gene_id"]]].tocsr()
    rna = ad.AnnData(X=gene_counts.astype(np.float32))
    sc.pp.highly_variable_genes(rna, flavor="seurat_v3", n_top_genes=NUM_HVG)
    genes["hvg"] = rna.var["highly_variable"].to_numpy()

    # --- promoter weights over scBasset's trained regions (mean over cCREs in TSS +- window)
    chrom = regions["chrom"].astype(str).to_numpy()
    start = regions["chromStart"].to_numpy(np.int64)
    end = regions["chromEnd"].to_numpy(np.int64)
    weights, counts = promoter_weights(genes, chrom, start, end, PROMOTER_WINDOW_BP)
    covered = counts > 0
    genes = genes[covered].reset_index(drop=True)
    genes["n_promoter_ccres"] = counts[covered]
    weights = weights[np.flatnonzero(covered)].tocsr()
    gene_counts = gene_counts[:, np.flatnonzero(covered)].tocsr()
    promoter_cols = np.unique(weights.indices)                       # CSR .indices = region (column) indices
    weights = weights[:, promoter_cols].tocsr()                      # genes x promoter cCREs
    promoter_names = regions.index.to_numpy(dtype=str)[promoter_cols]
    print(f"[genes] {len(genes):,} genes with >= 1 promoter cCRE ({int(genes['hvg'].sum()):,} HVG) | "
          f"{len(promoter_names):,} promoter cCREs among {len(regions):,} scBasset regions | "
          f"cCREs per gene median {int(np.median(genes['n_promoter_ccres']))}", flush=True)

    # --- raw ATAC on the promoter cCREs (columns must exist in the ATAC file)
    col = pd.Index(a.var_names.astype(str)).get_indexer(promoter_names)
    if (col < 0).any():
        raise ValueError(f"{(col < 0).sum()} promoter cCREs not found in --atac var_names")
    gt = X[:, col]

    # --- save
    np.savez(out / "ground_truth.npz",
             X=np.asarray(gt.todense(), dtype=np.uint8), obs_names=cells.astype(str),
             var_names=promoter_names, labels=np.asarray(labels, dtype=str), depth=depth.astype(np.int64))
    sparse.save_npz(out / "promoter_weights.npz", weights.astype(np.float32))
    sparse.save_npz(out / "rna_counts.npz", gene_counts)
    genes.to_csv(out / "genes.tsv", sep="\t", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "atac": args.atac, "rna_h5": args.rna_h5, "gtf": args.gtf, "scbasset_dir": args.scbasset_dir,
        "label_key": args.label_key, "promoter_window_bp": PROMOTER_WINDOW_BP, "num_hvg": NUM_HVG,
        "n_cells": int(len(cells)), "n_genes": int(len(genes)), "n_hvg": int(genes["hvg"].sum()),
        "n_promoter_ccres": int(len(promoter_names)),
    }, indent=2))
    print(f"[save] {len(cells):,} cells x {len(promoter_names):,} promoter cCREs; {len(genes):,} genes -> {out}",
          flush=True)


if __name__ == "__main__":
    main()