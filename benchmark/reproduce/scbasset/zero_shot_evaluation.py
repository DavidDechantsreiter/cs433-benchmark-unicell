import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.unicell_mae_atac.evaluation_utils import (  # noqa: E402
    SENTINEL_LABELS,
    evaluate_integration,
    load_zero_shot_config,
    save_integration_metrics,
)


def load_labels(dataset):
    # obs only (backed): labels and batches come from the eval h5ad, the matrix is not needed
    import anndata as ad

    label_key = dataset.get("label_key", "cell_type")
    batch_key = dataset.get("batch_key", "Batch (HSC)")
    adata = ad.read_h5ad(dataset["input_path"], backed="r")
    obs = adata.obs.copy()
    adata.file.close()
    for key in (label_key, batch_key):
        if key not in obs:
            raise KeyError(f"obs column {key!r} is absent from {dataset['input_path']}")

    labels = obs[label_key].astype(str).str.strip()
    keep = ~obs[label_key].isna() & ~labels.str.lower().isin(SENTINEL_LABELS)
    if not keep.all():
        print(f"[filter] {dataset['name']}: removing {int((~keep).sum())} cells without a label", flush=True)
    obs = obs[keep.to_numpy()]
    batches = obs[batch_key].astype(str).str.strip()
    if obs[batch_key].isna().any() or batches.str.lower().isin(SENTINEL_LABELS).any():
        raise ValueError(f"{dataset['name']} contains missing batch labels")
    return obs.index.astype(str).to_numpy(), obs[label_key].astype(str).to_numpy(), batches.to_numpy()


def load_embeddings(path, cell_ids, dataset_name):
    # embeddings.npz from zero_shot_extraction.py (or any model saving embeddings + obs_names), reordered to cell_ids
    data = np.load(path, allow_pickle=False)
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    position = {name: i for i, name in enumerate(np.asarray(data["obs_names"], dtype=str))}
    missing = [cell for cell in cell_ids if cell not in position]
    if missing:
        raise ValueError(f"{dataset_name}: {len(missing)} labeled cells have no embedding in {path} (e.g. {missing[:3]})")
    unused = len(position) - len(cell_ids)
    if unused:
        print(f"[align] {dataset_name}: {unused} embedded cells are not scored (filtered from the eval h5ad)", flush=True)
    return embeddings[[position[cell] for cell in cell_ids]]


def run(config):
    model = config.get("model", "scbasset")
    model_label = config.get("model_label", "scBasset")
    results = {}
    for dataset in config["datasets"]:
        name = dataset["name"]
        if dataset.get("batch_key") is None:
            # scib batch metrics need >= 2 batches
            print(f"[skip] {name}: no batch_key, the integration metrics need batches", flush=True)
            continue
        # the shared config loader expands only input_path and top-level *_path keys, so expand ${...} here
        embedding_path = Path(os.path.expandvars(dataset.get("embedding_path") or str(Path(config["output_path"]) / name / "embeddings.npz")))
        print(f"[load] {model_label} dataset={name} embeddings={embedding_path}", flush=True)
        cell_ids, labels, batches = load_labels(dataset)
        embeddings = load_embeddings(embedding_path, cell_ids, name)

        # hdma: labels must be cell_type_L2 ("<organ> <type>"), scored per organ and averaged
        metrics, unit_rows = evaluate_integration(embeddings, labels, batches, name)
        results[name] = {"metrics": metrics, "units": unit_rows}
        print(f"[metrics] {name}: {json.dumps(metrics, sort_keys=True)}", flush=True)
        del embeddings
        gc.collect()

    metrics_path = Path(config.get("metrics_path") or Path(config["output_path"]) / "zero_shot" / "plot_metrics.csv")
    save_integration_metrics(metrics_path, results, model, model_label)
    return {"output_path": str(metrics_path), "datasets": results}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Score saved embeddings (scBasset by default) with the zero-shot integration suite (scib metrics).",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("zero_shot_eval.yaml")),
        help="scBasset YAML path.",
    )
    parser.add_argument("--datasets", nargs="+", default=None, help="Only score these dataset names.")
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
