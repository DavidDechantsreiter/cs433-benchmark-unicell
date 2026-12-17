"""Tiny, seeded dummy inputs with the same schema as the real data (values are meaningless).

Everything the tier-1 smoke test needs, written under --out (default: dummy_data/ next to this folder):

  genomes/hg38/hg38.fa                        random ACGT for chr1-chr3 (scBasset reads 1,344 bp around each cCRE)
  genomes/annotation/gencode.v32.annotation.gtf.gz   'gene' lines whose TSSs fall near dummy cCREs
  datasets/mbdrc.h5ad        cCRE coordinates in var (chrom/chromStart/chromEnd); also the var reference
  datasets/buenrostro.h5ad   var names "0".."n-1", no coordinates (as the real file: needs --var-reference)
  datasets/hdma.h5ad         cell_type_L1, cell_type_L2 = "<Organ> <type>" for all 12 HDMA organs, Batch (HSC)
  datasets/pbmc10k_atac.h5ad cell_type, no batch column
  datasets/pbmc10k_rna_filtered_feature_bc_matrix.h5   10x layout, same barcodes as the ATAC file
  datasets/pbmc10k_rna_annotated.h5ad                  obs cell_type (the RNA annotation used in Fig. 4c)
  eval_data/supervised_fine_tune_cell_type/<hdma|mbdrc>/{manifest.json,train.jsonl,test.jsonl}

All h5ads share one vocabulary of --n-ccres cCREs (configs set expected_num_features to match). X is a binary
CSR matrix drawn from cell-type accessibility profiles, so clustering has something to find.

    python dummy/make_dummy_data.py --out dummy_data

Subcommand for the UniCell stand-in (UniCell itself is not in this repo; see README, tier 3):
    python dummy/make_dummy_data.py fake-denoised --cells <embeddings.npz|ground_truth.npz> \
        --peaks <ground_truth.npz|regions.npy> --out unicell_denoised.npz
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

CHROMS = {"chr1": 400_000, "chr2": 400_000, "chr3": 400_000}
HDMA_ORGANS = {"AG": "Adrenal", "BR": "Brain", "EY": "Eye", "HT": "Heart", "LI": "Liver", "LU": "Lung",
               "MU": "Muscle", "SK": "Skin", "SP": "Spleen", "ST": "Stomach", "TM": "Thymus", "TR": "Thyroid"}


def ccre_vocabulary(n, rng):
    """n non-overlapping cCREs (150-350 bp) spread over CHROMS, away from the chromosome ends."""
    per = np.diff(np.linspace(0, n, len(CHROMS) + 1).astype(int))
    rows = []
    for (chrom, length), m in zip(CHROMS.items(), per):
        starts = np.sort(rng.choice(np.arange(2_000, length - 2_000, 400), size=m, replace=False))
        ends = starts + rng.integers(150, 350, size=m)
        rows += [(chrom, int(s), int(e)) for s, e in zip(starts, ends)]
    var = pd.DataFrame(rows, columns=["chrom", "chromStart", "chromEnd"])
    var.index = [f"{c}:{s}-{e}" for c, s, e in rows]
    return var


def accessibility(n_cells_per_type, n_ccres, rng, base=None):
    """Binary cells x cCREs from per-type profiles; returns (CSR, type index per cell)."""
    base = rng.beta(0.6, 6.0, size=n_ccres) if base is None else base
    types = np.repeat(np.arange(len(n_cells_per_type)), n_cells_per_type)
    profiles = np.clip(base[None, :] * rng.lognormal(0, 0.9, size=(len(n_cells_per_type), n_ccres)), 0, 0.9)
    depth = rng.lognormal(0, 0.3, size=types.size)[:, None]
    X = (rng.random((types.size, n_ccres)) < np.clip(profiles[types] * depth, 0, 0.95)).astype(np.float32)
    return sparse.csr_matrix(X), types


def write_h5ad(path, X, obs, var):
    import anndata as ad

    a = ad.AnnData(X=X, obs=obs, var=var)
    a.write_h5ad(path, compression="gzip")
    print(f"[h5ad] {path.name}: {a.n_obs} cells x {a.n_vars} cCREs, nnz {X.nnz:,}")


def genome(out, rng):
    path = out / "genomes" / "hg38" / "hg38.fa"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for chrom, length in CHROMS.items():
            seq = "".join(rng.choice(list("ACGT"), size=length))
            f.write(f">{chrom}\n" + "\n".join(seq[i:i + 60] for i in range(0, length, 60)) + "\n")
    print(f"[genome] {path}")


def genes_gtf(out, var, n_genes, rng):
    """GENCODE-like gene lines; each TSS lies within 1 kb of a random cCRE."""
    pick = rng.choice(len(var), size=n_genes, replace=n_genes > len(var))
    rows = []
    for g, j in enumerate(pick):
        chrom, s = var.iloc[j]["chrom"], int(var.iloc[j]["chromStart"])
        strand = "+" if rng.random() < 0.5 else "-"
        tss = s + int(rng.integers(-1000, 1000))
        length = int(rng.integers(2_000, 20_000))
        start, end = (tss, tss + length) if strand == "+" else (max(tss - length, 1), tss + 1)
        rows.append((chrom, start + 1, end, strand, f"ENSG{g:011d}", f"GENE{g}"))
    path = out / "genomes" / "annotation" / "gencode.v32.annotation.gtf.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        f.write("##description: dummy GENCODE-like annotation\n")
        for chrom, start, end, strand, gid, name in rows:
            f.write(f'{chrom}\tDUMMY\tgene\t{start}\t{end}\t.\t{strand}\t.\t'
                    f'gene_id "{gid}.1"; gene_type "protein_coding"; gene_name "{name}";\n')
    print(f"[gtf] {path}: {n_genes} genes")
    return [r[4] for r in rows], [r[5] for r in rows]


def rna_10x(path, barcodes, types, gene_ids, gene_names, rng):
    """10x filtered_feature_bc_matrix.h5 (genes x cells CSC), counts depend on the cell type."""
    import h5py

    n_types = types.max() + 1
    means = rng.lognormal(-1.0, 1.2, size=(n_types, len(gene_ids)))
    counts = rng.poisson(means[types] * rng.lognormal(0, 0.3, size=(types.size, 1)))
    M = sparse.csc_matrix(counts.T.astype(np.int32))               # genes x cells
    with h5py.File(path, "w") as h:
        g = h.create_group("matrix")
        g["barcodes"] = np.asarray(barcodes, dtype="S")
        g["data"], g["indices"], g["indptr"] = M.data, M.indices.astype(np.int64), M.indptr.astype(np.int64)
        g["shape"] = np.asarray(M.shape, dtype=np.int32)
        f = g.create_group("features")
        f["id"], f["name"] = np.asarray(gene_ids, dtype="S"), np.asarray(gene_names, dtype="S")
        f["feature_type"] = np.asarray(["Gene Expression"] * len(gene_ids), dtype="S")
        f["genome"] = np.asarray(["GRCh38"] * len(gene_ids), dtype="S")
    print(f"[10x] {path.name}: {len(gene_ids)} genes x {len(barcodes)} cells")


def sft_split(out, name, obs, label_key, rng):
    """manifest.json + train/test.jsonl (row_index, cell_id, cell_type), stratified 70/30."""
    d = out / "eval_data" / "supervised_fine_tune_cell_type" / name
    d.mkdir(parents=True, exist_ok=True)
    test = np.zeros(len(obs), bool)
    for _, idx in obs.groupby(label_key, observed=True).indices.items():
        test[rng.choice(idx, size=max(1, int(0.3 * len(idx))), replace=False)] = True
    for split, mask in (("train", ~test), ("test", test)):
        with (d / f"{split}.jsonl").open("w") as f:
            for i in np.flatnonzero(mask):
                f.write(json.dumps({"row_index": int(i), "cell_id": obs.index[i],
                                    "cell_type": str(obs[label_key].iloc[i])}) + "\n")
    (d / "manifest.json").write_text(json.dumps({"dataset": name, "splits": {
        "train": str((d / "train.jsonl").resolve()), "test": str((d / "test.jsonl").resolve())}}, indent=2))
    print(f"[sft] {name}: {(~test).sum()} train / {test.sum()} test")


def make_all(args):
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "datasets").mkdir(parents=True, exist_ok=True)
    genome(out, rng)
    var = ccre_vocabulary(args.n_ccres, rng)
    base = rng.beta(0.6, 6.0, size=len(var))

    # mBDRC-like: coordinates in var; also the var reference for files without coordinate names
    X, t = accessibility([100, 100, 100], len(var), rng, base)
    obs = pd.DataFrame({"cell_type": pd.Categorical(np.array(["Neuron", "Astro", "Oligo"])[t]),
                        "Batch (HSC)": pd.Categorical(np.where(np.arange(t.size) % 2, "mb_s1", "mb_s2"))},
                       index=[f"mbdrc_{i}" for i in range(t.size)])
    write_h5ad(out / "datasets" / "mbdrc.h5ad", X, obs, var)
    sft_split(out, "mbdrc", obs, "cell_type", rng)

    # Buenrostro-like: positional var names only
    X, t = accessibility([90, 80, 70, 60], len(var), rng, base)
    obs = pd.DataFrame({"cell_type": pd.Categorical(np.array(["HSC", "CMP", "GMP", "MEP"])[t]),
                        "Batch (HSC)": pd.Categorical(np.where(np.arange(t.size) % 2, "bm_1", "bm_2"))},
                       index=[f"buen_{i}" for i in range(t.size)])
    write_h5ad(out / "datasets" / "buenrostro.h5ad", X, obs, pd.DataFrame(index=[str(i) for i in range(len(var))]))

    # HDMA-like: 12 organs x 2 types (scIB is scored within each organ, so each needs > 90 cells and 2 batches)
    sizes = [args.hdma_cells_per_type] * (2 * len(HDMA_ORGANS))
    X, t = accessibility(sizes, len(var), rng, base)
    codes = list(HDMA_ORGANS)
    organ = np.array([codes[i // 2] for i in t])
    kind = np.where(t % 2 == 0, "Fibroblast", "Endothelial")
    obs = pd.DataFrame({
        "cell_type_L1": pd.Categorical([f"{o}_{i % 2}_{k}" for o, i, k in zip(organ, t, kind)]),
        "cell_type_L2": pd.Categorical([f"{HDMA_ORGANS[o]} {k}" for o, k in zip(organ, kind)]),
        "Batch (HSC)": pd.Categorical([f"{o}_s{i % 2 + 1}" for i, o in enumerate(organ)]),
    }, index=[f"hdma_{i}" for i in range(t.size)])
    write_h5ad(out / "datasets" / "hdma.h5ad", X, obs, var)
    sft_split(out, "hdma", obs, "cell_type_L2", rng)

    # PBMC10k-like multiome: ATAC h5ad, 10x RNA h5, annotated RNA h5ad
    types = ["CD14 Mono", "CD4 Naive", "CD8 Naive", "NK", "B naive"]
    X, t = accessibility([140, 120, 100, 80, 60], len(var), rng, base)
    barcodes = [f"AAAC{i:06d}-1" for i in range(t.size)]
    obs = pd.DataFrame({"cell_type": pd.Categorical(np.array(types)[t])}, index=barcodes)
    write_h5ad(out / "datasets" / "pbmc10k_atac.h5ad", X, obs, var)
    gene_ids, gene_names = genes_gtf(out, var, args.n_genes, rng)
    rna_10x(out / "datasets" / "pbmc10k_rna_filtered_feature_bc_matrix.h5", barcodes, t, gene_ids, gene_names, rng)
    import anndata as ad
    ad.AnnData(obs=obs.copy()).write_h5ad(out / "datasets" / "pbmc10k_rna_annotated.h5ad")
    (out / "README.txt").write_text(f"Dummy data from make_dummy_data.py (seed {args.seed}); values are meaningless.\n"
                                    f"n_ccres = expected_num_features = {len(var)}\n")
    print(f"[done] {out.resolve()}")


def fake_denoised(args):
    """UniCell stand-in: noisy probabilities over the requested cells x peaks (calibration 'global'), in the
    file format of denoise_unicell.py."""
    rng = np.random.default_rng(args.seed)
    cells = np.load(args.cells)["obs_names"].astype(str)
    peaks = (np.load(args.peaks, allow_pickle=False).astype(str) if args.peaks.endswith(".npy")
             else np.load(args.peaks)["var_names"].astype(str))
    X = np.full((len(cells), len(peaks)), 0.1, dtype=np.float32)
    gt = np.load(args.cells) if "X" in np.load(args.cells).files else None
    if gt is not None and list(gt["var_names"].astype(str)) == list(peaks):
        X = 0.6 * gt["X"].astype(np.float32) + 0.2                     # a little signal, so plots are not flat
    X = np.clip(X + rng.normal(0, 0.05, X.shape), 0.001, 0.999).astype(np.float32)
    # like denoise_unicell.py, also store raw logits and both calibration constants (appendix Fig. A3), chosen so
    # that the global calibration sigmoid(logits - ccre_offset - median(cell_constant)) gives back X
    ccre_offset = rng.normal(0, 0.5, len(peaks)).astype(np.float32)
    cell_constant = rng.normal(0, 0.5, len(cells)).astype(np.float32)
    logits = (np.log(X / (1 - X)) + ccre_offset[None, :] + np.median(cell_constant)).astype(np.float32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=X, logits=logits, ccre_offset=ccre_offset, cell_constant=cell_constant, obs_names=cells,
             var_names=peaks, calibration=np.array("global"))
    print(f"[fake] {X.shape} -> {args.out}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fake-denoised":
        p = argparse.ArgumentParser(prog="make_dummy_data.py fake-denoised")
        p.add_argument("--cells", required=True, help=".npz with obs_names (embeddings.npz or ground_truth.npz)")
        p.add_argument("--peaks", required=True, help="ground_truth.npz (var_names) or regions.npy")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", required=True)
        return fake_denoised(p.parse_args(sys.argv[2:]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "dummy_data"))
    p.add_argument("--n-ccres", type=int, default=2000)
    p.add_argument("--n-genes", type=int, default=2500, help="> 2,000: prepare_fig4b.py picks 2,000 HVGs")
    p.add_argument("--hdma-cells-per-type", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    make_all(p.parse_args())


if __name__ == "__main__":
    main()
