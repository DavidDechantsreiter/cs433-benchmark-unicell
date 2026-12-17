"""Train PeakVI on the scBasset regions/cells and save model, latent and (optionally) denoised accessibility.

Same layout as scbasset/zero_shot_extraction.py: one folder per dataset under output_path with
  model/                      PEAKVI.save (no anndata)
  embeddings.npz              latent (embeddings, obs_names), written right after training
  regions.npy / regions.csv   regions the model was trained on, in model order
  history.csv                 all training curves (save() drops history)
  peakvi_denoised.npz         only if the dataset sets denoise_peaks_from: X (cells x peaks, float32 p in [0,1]),
                              obs_names, var_names; same format as scbasset_denoised.npz
  peakvi_denoised_all.npz     only if the dataset sets denoise_all_regions: true; same, over all training regions
                              (Fig. 4c left)

Regions and cells are taken from the dataset's scBasset run (scbasset_dir: regions.npy + embeddings.npz), so
every method is scored on the identical matrix. Model and training use scvi-tools PEAKVI defaults (the paper's
setup) unless a key is set in the yaml; the effective values are printed. This deliberately does NOT use the
values of zero_shot_integration.py (50 epochs, batch 64, n_latent 50, n_hidden 128).

Denoised = model.get_normalized_accessibility(use_z_mean=True), without region factors or cell depth.

    python benchmark/reproduce/peakvi/train.py --config benchmark/reproduce/peakvi/train.yaml
    python benchmark/reproduce/peakvi/train.py --config benchmark/reproduce/peakvi/train.yaml --denoise-only

--denoise-only loads the saved model/ of each dataset instead of training and rewrites only the denoised files;
model/, embeddings.npz, regions.* and history.csv are left untouched.
"""
import argparse
import gc
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.unicell_mae_atac.evaluation_utils import load_zero_shot_config  # noqa: E402

COORD_COLUMNS = ["chrom", "chromStart", "chromEnd"]
MODEL_KEYS = ["n_hidden", "n_latent", "n_layers_encoder", "n_layers_decoder", "dropout_rate"]
TRAIN_KEYS = ["max_epochs", "batch_size", "lr", "train_size", "early_stopping", "early_stopping_patience",
              "n_epochs_kl_warmup", "accelerator", "devices"]


def overrides(config, keys):
    """Only keys set (non-null) in the yaml are passed on; everything else stays the scvi-tools default."""
    return {k: config[k] for k in keys if config.get(k) is not None}


def defaults_of(fn, keys):
    sig = inspect.signature(fn)
    return {k: sig.parameters[k].default for k in keys if k in sig.parameters}


def load_dataset(dataset, expected_num_features):
    """Raw h5ad -> binarised cells x regions, subset and ordered to the scBasset run's regions and cells."""
    import anndata as ad

    sb = Path(os.path.expandvars(dataset["scbasset_dir"]))
    regions = np.load(sb / "regions.npy").astype(str)
    cells = np.load(sb / "embeddings.npz")["obs_names"].astype(str)

    adata = ad.read_h5ad(dataset["input_path"])
    if adata.n_vars != expected_num_features:
        raise ValueError(f"{dataset['name']}: {adata.n_vars} features, expected {expected_num_features}")
    if not set(COORD_COLUMNS).issubset(adata.var.columns):
        raise ValueError(f"{dataset['name']}: var has no {COORD_COLUMNS}; regions are matched by var_names")
    col = adata.var_names.get_indexer(regions)
    row = adata.obs_names.get_indexer(cells)
    if (col < 0).any() or (row < 0).any():
        raise ValueError(f"{dataset['name']}: {(col < 0).sum()} scBasset regions / {(row < 0).sum()} cells "
                         f"not found in {dataset['input_path']}")
    adata = adata[row, col].copy()

    matrix = adata.X.tocsr() if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    matrix.data = np.ones_like(matrix.data, dtype=np.float32)          # binarise, as zero_shot_integration.py
    matrix.eliminate_zeros()
    adata.X = matrix.astype(np.float32)
    print(f"[data] {dataset['name']}: {adata.n_obs:,} cells x {adata.n_vars:,} regions (scBasset set), "
          f"density {matrix.nnz / np.prod(matrix.shape):.4f}", flush=True)
    return adata


def train_peakvi(adata, batch_key, config):
    import scvi

    scvi.settings.seed = int(config.get("seed", 42))
    scvi.model.PEAKVI.setup_anndata(adata, batch_key=batch_key)

    model_kwargs = overrides(config, MODEL_KEYS)
    train_kwargs = overrides(config, TRAIN_KEYS)
    if config.get("n_workers") is not None:
        n = int(config["n_workers"])
        train_kwargs["datasplitter_kwargs"] = {"num_workers": n, "persistent_workers": n > 0}

    model = scvi.model.PEAKVI(adata, **model_kwargs)
    train_defaults = defaults_of(scvi.model.PEAKVI.train, TRAIN_KEYS)
    print(f"[model] scvi-tools {scvi.__version__} | n_hidden={model.module.n_hidden} "
          f"n_latent={model.module.n_latent} | yaml overrides: {model_kwargs or 'none'}", flush=True)
    print(f"[train] {dict(train_defaults, **{k: v for k, v in train_kwargs.items() if k in train_defaults})} "
          f"| yaml overrides: {train_kwargs or 'none'}", flush=True)
    model.train(**train_kwargs)
    return model


def save_history(model, path):
    hist = [df.rename(columns=lambda c, k=k: k) for k, df in model.history.items()]
    pd.concat(hist, axis=1).to_csv(path)


def load_peakvi(adata, batch_key, config, output_dir):
    """Saved model/ -> PEAKVI, after checking that adata has the regions in the order the model was trained on."""
    import scvi

    scvi.settings.seed = int(config.get("seed", 42))
    regions = np.load(output_dir / "regions.npy").astype(str)
    if not np.array_equal(np.asarray(adata.var_names, dtype=str), regions):
        raise ValueError(f"regions of {output_dir} differ from the current scBasset regions; retrain instead")
    scvi.model.PEAKVI.setup_anndata(adata, batch_key=batch_key)
    model = scvi.model.PEAKVI.load(str(output_dir / "model"), adata=adata)
    print(f"[model] loaded {output_dir / 'model'} (no training)", flush=True)
    return model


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


def denoise(model, adata, regions, path, batch_size, meta):
    """get_normalized_accessibility (z mean, no region factors / depth) for regions -> npz (X, obs_names, var_names)."""
    regions = np.asarray(regions, dtype=str)
    missing = pd.Index(regions).difference(adata.var_names)
    if len(missing):
        raise ValueError(f"{len(missing)} query regions not in the training regions, e.g. {list(missing[:3])}")
    X = model.get_normalized_accessibility(adata, region_list=list(regions), use_z_mean=True,
                                           batch_size=batch_size, return_numpy=True)
    np.savez(path, X=np.asarray(X, dtype=np.float32), obs_names=np.asarray(adata.obs_names, dtype=str),
             var_names=regions)
    print(f"[denoise] {X.shape[0]:,} cells x {X.shape[1]:,} regions -> {path}", flush=True)
    write_meta(path, n_cells=int(X.shape[0]), n_regions=int(X.shape[1]),
               denoising="get_normalized_accessibility(use_z_mean=True): no region factors, no cell depth", **meta)


def run(config, denoise_only=False):
    import torch

    expected_num_features = int(config.get("expected_num_features", 2348854))
    saved = {}
    for dataset in config["datasets"]:
        print(f"[load] PeakVI dataset={dataset['name']} path={dataset['input_path']}", flush=True)
        adata = load_dataset(dataset, expected_num_features)
        batch_key = dataset.get("batch_key")
        if batch_key is not None and batch_key not in adata.obs:
            raise KeyError(f"{dataset['name']}: batch_key {batch_key!r} not in obs")

        output_dir = Path(config["output_path"]) / dataset["name"]
        bs = int(config.get("inference_batch_size", 256))
        if denoise_only:
            model = load_peakvi(adata, batch_key, config, output_dir)
        else:
            model = train_peakvi(adata, batch_key, config)

            # save everything right after training, before any further computation
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save(str(output_dir / "model"), overwrite=True, save_anndata=False)
            np.savez(output_dir / "embeddings.npz",
                     embeddings=np.asarray(model.get_latent_representation(batch_size=bs), dtype=np.float32),
                     obs_names=np.asarray(adata.obs_names, dtype=str))
            np.save(output_dir / "regions.npy", np.asarray(adata.var_names, dtype=str))
            adata.var[COORD_COLUMNS].to_csv(output_dir / "regions.csv")
            save_history(model, output_dir / "history.csv")
            print(f"[save] model + embeddings + {adata.n_vars:,} regions + history -> {output_dir}", flush=True)

        meta = {"dataset": dataset, "config": {k: v for k, v in config.items() if k != "datasets"},
                "denoise_only": denoise_only, "model_dir": str(output_dir / "model"),
                "seed": int(config.get("seed", 42))}
        if dataset.get("denoise_peaks_from"):
            peaks = np.load(os.path.expandvars(dataset["denoise_peaks_from"]))["var_names"].astype(str)
            denoise(model, adata, peaks, output_dir / "peakvi_denoised.npz", bs, meta)
        if dataset.get("denoise_all_regions"):
            denoise(model, adata, adata.var_names, output_dir / "peakvi_denoised_all.npz", bs, meta)

        saved[dataset["name"]] = str(output_dir)
        del adata, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return saved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train PeakVI on the scBasset regions/cells; save model, "
                                                 "latent and denoised accessibility.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("train.yaml")), help="PeakVI YAML path.")
    parser.add_argument("--denoise-only", action="store_true",
                        help="Load each dataset's saved model/ instead of training; rewrite only the denoised files.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(run(load_zero_shot_config(args.config), denoise_only=args.denoise_only), indent=2))


if __name__ == "__main__":
    main()
