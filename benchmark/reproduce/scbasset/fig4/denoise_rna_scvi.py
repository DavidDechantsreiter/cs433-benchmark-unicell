"""Fig. 4b: scVI-denoised RNA, the reference the scBasset paper correlates ATAC gene scores against.

Trains scVI on the RNA counts written by prepare_fig4b.py (all genes, no batch key) with the paper's settings:
n_layers=1, n_hidden=768, n_latent=64, dropout_rate=0.2, max_epochs=1000 with early stopping on elbo_validation
(other settings: scvi-tools defaults). By default the checkpoint with the lowest validation loss is restored at the
end (--last-epoch keeps the final one instead). Denoised RNA = get_normalized_expression averaged over 10 posterior
samples; plot_fig4b.py --rna then scales it to 1e4 per cell + log2(x + 1), the same as raw counts.

    python benchmark/reproduce/scbasset/fig4/denoise_rna_scvi.py \
        --data-dir /mlbio_scratch/dechants/outputs/fig4/b/pbmc10k

Outputs in --data-dir (--out-dir to change):
    rna_scvi.npz          X (dense float32 cells x genes), obs_names (= ground_truth order), var_names (= genes.tsv gene_id)
    rna_scvi_latent.npz   latent (posterior mean, cells x 64), obs_names
    rna_scvi_history.csv  elbo_train / elbo_validation per epoch
    scvi_model/           the trained model

Run with .venv-baselines (scvi-tools) on a GPU.
"""
import argparse
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scvi
from scipy import sparse


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder written by prepare_fig4b.py")
    p.add_argument("--out-dir", help="where to write the outputs (default: --data-dir)")
    p.add_argument("--last-epoch", action="store_true",
                   help="keep the final epoch instead of restoring the lowest elbo_validation checkpoint")
    p.add_argument("--n-samples", type=int, default=10, help="posterior samples averaged for the denoised RNA")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-epochs", type=int, default=1000, help="report: 1000 with early stopping")
    args = p.parse_args()

    data = Path(args.data_dir)
    out = Path(args.out_dir) if args.out_dir else data
    out.mkdir(parents=True, exist_ok=True)

    gt = np.load(data / "ground_truth.npz", allow_pickle=False)
    cells = gt["obs_names"].astype(str)
    gene_ids = pd.read_csv(data / "genes.tsv", sep="\t")["gene_id"].to_numpy(dtype=str)   # not object: np.load(allow_pickle=False)
    counts = sparse.load_npz(data / "rna_counts.npz").tocsr().astype(np.float32)
    if counts.shape != (len(cells), len(gene_ids)):
        raise ValueError(f"rna_counts {counts.shape} vs {len(cells)} cells x {len(gene_ids)} genes")
    if not np.allclose(counts.data, np.round(counts.data)):
        raise ValueError("rna_counts.npz is not integer counts")
    adata = ad.AnnData(X=counts, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=gene_ids))
    print(f"[data] {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)

    scvi.settings.seed = args.seed
    scvi.model.SCVI.setup_anndata(adata)
    model = scvi.model.SCVI(adata, n_layers=1, n_hidden=768, n_latent=64, dropout_rate=0.2)
    with tempfile.TemporaryDirectory(dir=out) as ckpt_dir:
        callbacks = [] if args.last_epoch else [
            scvi.train.SaveCheckpoint(dirpath=ckpt_dir, monitor="elbo_validation", load_best_on_end=True)]
        model.train(max_epochs=args.max_epochs, early_stopping=True, callbacks=callbacks)
    history = pd.concat([model.history[k] for k in ("elbo_train", "elbo_validation")], axis=1)
    best = history["elbo_validation"].idxmin()
    kept = f"epoch {len(history) - 1} (last)" if args.last_epoch else f"epoch {best} (best validation)"
    print(f"[train] stopped after {len(history)} epochs | best elbo_validation "
          f"{history['elbo_validation'].min():.2f} at epoch {best} | kept {kept}", flush=True)

    model.save(str(out / "scvi_model"), overwrite=True)
    history.to_csv(out / "rna_scvi_history.csv")
    norm = model.get_normalized_expression(n_samples=args.n_samples, return_mean=True)
    norm = np.asarray(norm.to_numpy() if hasattr(norm, "to_numpy") else norm, dtype=np.float32)
    np.savez(out / "rna_scvi.npz", X=norm, obs_names=cells, var_names=gene_ids)
    latent = np.asarray(model.get_latent_representation(), dtype=np.float32)
    np.savez(out / "rna_scvi_latent.npz", latent=latent, obs_names=cells)
    print(f"[save] rna_scvi.npz {norm.shape} | rna_scvi_latent.npz {latent.shape} -> {out}", flush=True)


if __name__ == "__main__":
    main()
