import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.unicell_mae_atac.evaluation_utils import (  # noqa: E402
    evaluate_integration,
    load_evaluation_data,
    load_zero_shot_config,
    save_integration_metrics,
)


def prepare_peakvi_data(adata, top_n_peaks):
    matrix = (
        adata.X.tocsr().copy()
        if sparse.issparse(adata.X)
        else sparse.csr_matrix(adata.X)
    )
    matrix.data = np.ones_like(matrix.data, dtype=np.float32)
    matrix.eliminate_zeros()
    top_n_peaks = int(top_n_peaks)
    if 0 < top_n_peaks < adata.n_vars:
        peak_counts = np.asarray(matrix.getnnz(axis=0)).reshape(-1)
        selected = np.sort(
            np.argpartition(peak_counts, -top_n_peaks)[-top_n_peaks:]
        )
        adata = adata[:, selected].copy()
        matrix = matrix[:, selected].tocsr()
    adata.X = matrix.astype(np.float32)
    return adata


def extract_peakvi_embeddings(adata, batch_key, config):
    import scvi

    seed = int(config.get("seed", 42))
    scvi.settings.seed = seed
    scvi.model.PEAKVI.setup_anndata(adata, batch_key=batch_key)
    model = scvi.model.PEAKVI(
        adata,
        n_latent=int(config.get("n_latent", 50)),
        n_hidden=int(config.get("n_hidden", 128)),
        n_layers_encoder=int(config.get("n_layers_encoder", 2)),
        n_layers_decoder=int(config.get("n_layers_decoder", 2)),
        dropout_rate=float(config.get("dropout_rate", 0.1)),
    )
    model.train(
        max_epochs=int(config.get("max_epochs", 50)),
        batch_size=int(config.get("batch_size", 64)),
        lr=float(config.get("learning_rate", 1.0e-4)),
        accelerator=config.get("accelerator", "auto"),
        devices=config.get("devices", "auto"),
        train_size=float(config.get("train_size", 0.9)),
        early_stopping=bool(config.get("early_stopping", True)),
        early_stopping_patience=int(config.get("early_stopping_patience", 20)),
    )
    embeddings = model.get_latent_representation(
        batch_size=int(config.get("inference_batch_size", 256)),
    )
    return np.asarray(embeddings, dtype=np.float32), model


def run(config, output_path=None):
    import torch

    expected_num_features = int(config.get("expected_num_features", 2348854))
    results = {}
    for dataset in config["datasets"]:
        print(f"[load] PeakVI dataset={dataset['name']} path={dataset['input_path']}")
        adata, label_key, batch_key = load_evaluation_data(
            dataset,
            expected_num_features,
        )
        adata = prepare_peakvi_data(adata, config.get("top_n_peaks", 0))
        embeddings, model = extract_peakvi_embeddings(adata, batch_key, config)
        metrics, unit_rows = evaluate_integration(
            embeddings,
            adata.obs[label_key].astype(str).to_numpy(),
            adata.obs[batch_key].astype(str).to_numpy(),
            dataset["name"],
        )
        results[dataset["name"]] = {"metrics": metrics, "units": unit_rows}
        print(f"[metrics] {dataset['name']}: {json.dumps(metrics, sort_keys=True)}")
        del adata, embeddings, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_path = Path(output_path or config["output_path"])
    save_integration_metrics(output_path, results, "peakvi", "PeakVI")
    return {"output_path": str(output_path), "datasets": results}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate PeakVI on configured zero-shot datasets.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("zero_shot_eval.yaml")),
        help="PeakVI evaluation YAML path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV override.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = run(load_zero_shot_config(args.config), args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
