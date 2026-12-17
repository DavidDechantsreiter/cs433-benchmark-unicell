"""Fig. 4: scBasset denoised accessibility for a set of query peaks (e.g. the marker peaks).

denoised(cell, region) = sigmoid( region_embedding(DNA) . cell_embedding )
i.e. the model's prediction WITHOUT the per-cell bias (intercept), which mainly captures depth.
(The batch-embedding term is also left out, so the result is batch-corrected; scBasset paper.)

Only the query regions are run through the CNN, so this is fast; all cells the model was trained on
are scored. Output: .npz with X (cells x peaks, float32 in [0,1]), obs_names, var_names.

    python denoise_scbasset.py \
        --input /mlbio_scratch/guohang/dataset/HDMA/processed/inhouse_encode4/HDMA-cell_by_cCRE.h5ad \
        --scbasset-dir /mlbio_scratch/dechants/outputs/scbasset/srs/hdma \
        --peaks-from /mlbio_scratch/dechants/outputs/fig4/hdma_var_L2/ground_truth.npz \
        --batch-key "Batch (HSC)" \
        --out /mlbio_scratch/dechants/outputs/fig4/hdma_var_L2/scbasset_denoised.npz

Instead of --peaks-from, --regions takes a .npy of region names, e.g. the model's own regions.npy to
denoise every training region (Fig. 4c left).
"""
import argparse
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def write_meta(out, args=None, **fields):
    """<out stem>.meta.json next to an output: command line, arguments, run settings, git commit, time."""
    import json
    import subprocess
    import time

    def git(*cmd):      # None where git is not installed (e.g. the Docker image), so the output is still written
        try:
            return subprocess.run(["git", *cmd], cwd=Path(__file__).resolve().parent, capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            return None

    status = git("status", "--porcelain")

    meta = {"argv": sys.argv, "args": vars(args) if args is not None else None, **fields,
            "git_commit": git("rev-parse", "HEAD"), "git_uncommitted_changes": None if status is None else bool(status),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = Path(out).with_suffix(".meta.json")
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"[meta] {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="the cell x cCRE h5ad the model was trained on (for batch labels)")
    p.add_argument("--scbasset-dir", required=True, help="folder with model/, regions.csv, embeddings.npz")
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--peaks-from", help=".npz with var_names = query peaks (ground_truth.npz)")
    q.add_argument("--regions", help=".npy of query region names (e.g. <scbasset-dir>/regions.npy for all regions)")
    p.add_argument("--batch-key", default=None, help="obs column used as batch_key in training (None if none)")
    p.add_argument("--genome-name", default="hg38")
    p.add_argument("--genome-dir", default=os.environ.get("GENOME_DIR"), help="genomepy folder (default: $GENOME_DIR)")
    p.add_argument("--no-install-genome", dest="install_genome", action="store_false",
                   help="load the local FASTA under --genome-dir without asking genomepy to download")
    p.add_argument("--region-batch", type=int, default=256)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import scvi
    import torch
    from scvi.external import SCBASSET

    sb = Path(args.scbasset_dir)
    regions = pd.read_csv(sb / "regions.csv", index_col=0)               # chrom, chromStart, chromEnd
    cells = np.load(sb / "embeddings.npz")["obs_names"].astype(str)        # model's cell order
    if args.regions:
        peaks = np.load(args.regions).astype(str)
    else:
        peaks = np.load(args.peaks_from)["var_names"].astype(str)
    missing = pd.Index(peaks).difference(regions.index)
    if len(missing):
        raise ValueError(f"{len(missing)} query peaks were not in the scBasset training regions, e.g. {list(missing[:3])}")
    print(f"[setup] {len(peaks)} query peaks x {len(cells):,} model cells", flush=True)

    # cells x query-peaks AnnData with the REAL raw matrix. X isn't used for prediction, but scvi refuses to
    # load a normal model with an all-zero sparse X (it treats that as "minified" data).
    gt = np.load(args.peaks_from) if args.peaks_from else {}
    if "X" in gt and "obs_names" in gt:
        pos = pd.Index(gt["obs_names"].astype(str)).get_indexer(cells)
        if (pos < 0).any():
            raise ValueError(f"{(pos < 0).sum()} model cells missing from {args.peaks_from}")
        Xq = sparse.csr_matrix(np.asarray(gt["X"])[pos].astype(np.float32))
    else:
        Xq = sparse.csr_matrix((len(cells), len(peaks)), dtype=np.float32)
    if Xq.nnz == 0:
        Xq[0, 0] = 1.0                                                     # guard against the minified-data check
    obs = pd.DataFrame(index=cells)
    if args.batch_key:
        src = ad.read_h5ad(args.input, backed="r")
        obs[args.batch_key] = src.obs[args.batch_key].astype(str).reindex(cells).values
        if obs[args.batch_key].isna().any():
            raise ValueError("some model cells have no batch label in --input")
    adata = ad.AnnData(Xq, obs=obs, var=regions.loc[peaks].copy())

    scvi.data.add_dna_sequence(adata, chr_var_key="chrom", start_var_key="chromStart", end_var_key="chromEnd",
                               genome_name=args.genome_name, genome_dir=args.genome_dir,
                               install_genome=args.install_genome)
    bdata = adata.transpose()                                              # regions x cells, as in training
    model = SCBASSET.load(str(sb / "model"), adata=bdata)
    module = model.module.eval()
    device = next(module.parameters()).device

    codes = np.asarray(bdata.obsm["dna_code"], dtype=np.int64)
    cell_emb = module.cell_embedding                                       # [latent, n_cells]
    print(f"[model] cell_embedding {tuple(cell_emb.shape)} on {device} | dna codes {codes.shape}", flush=True)
    if cell_emb.shape[1] != len(cells):
        raise ValueError("cell_embedding width != number of cells in embeddings.npz")

    out_rows = []
    with torch.no_grad():
        for i in range(0, len(codes), args.region_batch):
            dna = torch.as_tensor(codes[i:i + args.region_batch], device=device)
            region = module.inference(dna_code=dna)["region_embedding"]   # [regions, latent]
            out_rows.append(torch.sigmoid(region @ cell_emb).float().cpu().numpy())   # no cell bias
    X = np.concatenate(out_rows, axis=0).T.astype(np.float32)             # cells x peaks

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X, obs_names=cells, var_names=peaks)
    write_meta(args.out, args, n_cells=len(cells), n_regions=len(peaks),
               denoising="sigmoid(region_embedding . cell_embedding): no cell intercept (depth), no batch term",
               seed="none (deterministic forward pass)")
    print(f"[save] {X.shape} | value range {X.min():.3f}–{X.max():.3f}, mean {X.mean():.3f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()