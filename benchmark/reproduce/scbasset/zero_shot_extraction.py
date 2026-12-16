import argparse
import gc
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

from benchmark.unicell_mae_atac.evaluation_utils import (
    load_evaluation_data,
    load_zero_shot_config,
)

COORD_COLUMNS = ["chrom", "chromStart", "chromEnd"]
# training settings a dataset entry in the yaml may override (e.g. hdma: batch_size 64, early_stopping false)
TRAINING_KEYS = ("seed", "max_epochs", "batch_size", "n_workers", "early_stopping", "early_stopping_monitor",
                 "early_stopping_min_delta", "early_stopping_patience")
def attach_reference_coordinates(adata, reference_path):
    if set(COORD_COLUMNS).issubset(adata.var.columns):
        return adata                                    # HDMA / mBDRC already have them
    import anndata as ad
    ref = ad.read_h5ad(reference_path, backed="r")
    if ref.n_vars != adata.n_vars:
        raise ValueError(f"feature count mismatch: {adata.n_vars} vs reference {ref.n_vars}")
    adata.var = ref.var[COORD_COLUMNS].copy()           # positional match: column j = cCRE j
    adata.var_names = ref.var_names.astype(str)         # feature_id, e.g. chr1:10033-10250
    return adata


def prepare_scbasset_data(adata, min_cell_frac):
    matrix = (
        adata.X.tocsr().copy()
        if sparse.issparse(adata.X)
        else sparse.csr_matrix(adata.X)
    )
    matrix.data = np.ones_like(matrix.data, dtype=np.float32)
    matrix.eliminate_zeros()
    frac_open = np.asarray(matrix.getnnz(axis=0)).ravel() / matrix.shape[0] # for each region gives the mean of cells that has it
    selected = np.flatnonzero(frac_open >= float(min_cell_frac))

    adata = adata[:, selected].copy()
    matrix = matrix[:, selected].tocsr()
    adata.X = matrix.astype(np.float32)
    print(f"[regions] kept {len(selected)} regions open in >= {min_cell_frac:.0%} of cells", flush=True)
    return adata


def extract_scbasset_embeddings(adata, batch_key, config):
    import scvi
    from scvi.external import SCBASSET

    seed = int(config.get("seed", 42))
    scvi.settings.seed = seed

    # need to add the DNA window that scbasset expects
    scvi.data.add_dna_sequence(
        adata,
        chr_var_key = 'chrom',
        start_var_key = 'chromStart',
        end_var_key = 'chromEnd',
        genome_name=config.get("genome_name", "hg38"),
        genome_dir=os.path.expandvars(str(config.get("genome_dir", "${GENOME_DIR}"))),
        install_genome=bool(config.get("install_genome", True)),   # false: use the local FASTA, no download
    )
    
    # scbasset wants regions x cells so we need to transpose
    bdata = adata.transpose()

    SCBASSET.setup_anndata(
        bdata,
        dna_code_key='dna_code',
        batch_key=batch_key,
    )

    # dry run with scbasset defaults
    model = SCBASSET(
        bdata,
        n_bottleneck_layer=int(config.get("n_bottleneck_layer", 32)),
    )

    model.train(
        max_epochs=int(config.get("max_epochs", 1000)),
        accelerator=config.get("accelerator", "auto"),
        devices=config.get("devices", "auto"),
        batch_size=int(config.get("batch_size", 128)),
        early_stopping=bool(config.get("early_stopping", True)),
        early_stopping_monitor=config.get('early_stopping_monitor', 'auroc_train'),
        early_stopping_min_delta=config.get('early_stopping_min_delta', 1e-6),
        early_stopping_patience=config.get('early_stopping_patience', 45),  # original value is 50 (scvi default is 45)
        datasplitter_kwargs={
            "num_workers": int(config.get('n_workers', 6)),
            "persistent_workers": int(config.get('n_workers', 6)) > 0,   # PyTorch refuses it with 0 workers
            "pin_memory": True} #speed up
    )

    embeddings = model.get_latent_representation()
    return np.asarray(embeddings, dtype=np.float32), model


def run(config):
    import torch

    seed = int(config.get("seed", 42))
    expected_num_features = int(config.get("expected_num_features", 2348854))
    rows = []
    saved = {}

    for dataset in config["datasets"]:
        print(f"[load] scBasset dataset={dataset['name']} path={dataset['input_path']}")
        if dataset.get("batch_key") is None:
            # single-batch data (e.g. PBMC10k multiome): the shared loader requires a batch column
            import anndata as ad
            adata = ad.read_h5ad(dataset["input_path"])
            if adata.n_vars != expected_num_features:
                raise ValueError(f"{dataset['name']}: {adata.n_vars} features, expected {expected_num_features}")
            label_key, batch_key = dataset.get("label_key"), None
        else:
            adata, label_key, batch_key = load_evaluation_data(dataset, expected_num_features)
        adata = attach_reference_coordinates(adata, config["var_reference_path"])
        adata = prepare_scbasset_data(adata, dataset['min_cell_frac'])
        train_config = {**config, **{key: dataset[key] for key in TRAINING_KEYS if key in dataset}}
        print(f"[train] {dataset['name']}: " + ", ".join(f"{key}={train_config.get(key)}" for key in TRAINING_KEYS), flush=True)
        embeddings, model = extract_scbasset_embeddings(adata, batch_key, train_config)

        output_dir = Path(config["output_path"]) / dataset['name']
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(output_dir / 'model'), overwrite=True, save_anndata=False)
        np.savez(
            output_dir / "embeddings.npz",
            embeddings=embeddings,
            obs_names=np.asarray(adata.obs_names, dtype=str),
        )
        # which regions (cCREs) the model was trained on, in model order: needed to rebuild inputs for denoising
        np.save(output_dir / "regions.npy", np.asarray(adata.var_names, dtype=str))
        adata.var[COORD_COLUMNS].to_csv(output_dir / "regions.csv")
        model.history["auroc_train"].to_csv(output_dir / f"{dataset['name']}_history_auroc_train.csv") # save() drops history
        pd.concat(model.history.values(), axis=1).to_csv(output_dir / f"{dataset['name']}_history.csv")  # all logged metrics
        saved[dataset["name"]] = str(output_dir)

        print(f"[save] model + embeddings + {adata.n_vars} regions -> {output_dir}", flush=True)

        #clean up
        del adata, embeddings, model
        gc.collect()
        if torch.cuda.is_available():
             torch.cuda.empty_cache()

    #save_metric_rows(output_path, rows)
    return saved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train scBasset on configured zero-shot datasets and save models/embeddings.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("zero_shot_eval.yaml")),
        help="scBasset YAML path.",
    )
    parser.add_argument("--datasets", nargs="+", default=None, help="Only train these dataset names.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_zero_shot_config(args.config)
    if args.datasets:
        config["datasets"] = [dataset for dataset in config["datasets"] if dataset["name"] in args.datasets]
    result = run(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
