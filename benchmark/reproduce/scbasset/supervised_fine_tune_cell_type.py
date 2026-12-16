import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.unicell_mae_atac.evaluation_utils import (  # noqa: E402
    read_json,
    read_jsonl,
    set_seed,
    write_csv,
)
# same linear probe (and settings) as UniCell / EpiAgent in this task
from benchmark.unicell_mae_atac.supervised_fine_tune_cell_type import train_linear_head  # noqa: E402


def load_config(config_path):
    config_path = Path(os.path.expandvars(str(config_path))).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    for key in ("eval_data_root", "output_path", "datasets"):
        if key not in config:
            raise KeyError(f"missing required scBasset SFT config key: {key}")
    for key in ("eval_data_root", "output_path"):
        path = Path(os.path.expandvars(str(config[key]))).expanduser()
        config[key] = str(
            path if path.is_absolute() else (config_path.parent / path).resolve()
        )
    for dataset in config["datasets"]:
        path = Path(os.path.expandvars(dataset["input_path"])).expanduser()
        dataset["input_path"] = str(
            path if path.is_absolute() else (config_path.parent / path).resolve()
        )
    return config

def validate_split_records(adata, records, dataset_name):
    for record in records:
        row_index = int(record["row_index"])
        if row_index < 0 or row_index >= adata.n_obs:
            raise ValueError(
                f"{dataset_name} manifest row {row_index} is out of bounds"
            )
        if str(adata.obs_names[row_index]) != str(record["cell_id"]):
            raise ValueError(
                f"{dataset_name} manifest does not match the configured h5ad"
            )


def evaluate_dataset(config, dataset):
    import anndata as ad

    dataset_name = dataset["name"]
    manifest_path = (
        Path(config["eval_data_root"])
        / "supervised_fine_tune_cell_type"
        / dataset_name
        / "manifest.json"
    )
    manifest = read_json(manifest_path)
    train_records = read_jsonl(manifest["splits"]["train"])
    test_records = read_jsonl(manifest["splits"]["test"])
    adata = ad.read_h5ad(dataset["input_path"], backed="r")
    expected_num_features = int(config.get("expected_num_features", 2348854))
    if adata.n_vars != expected_num_features:
        raise ValueError(
            f"{dataset_name} has {adata.n_vars} features, "
            f"expected {expected_num_features}"
        )
    validate_split_records(
        adata,
        [*train_records, *test_records],
        dataset_name,
    )

    # label_key set: take labels from that obs column (by row) instead of the manifest's cell_type,
    # e.g. HDMA cell_type_L2 on the existing split (the manifests hold the old cell_type = cell_type_L1)
    label_key = dataset.get("label_key")
    if label_key:
        obs_labels = adata.obs[label_key].astype(str).to_numpy()
        label_of = lambda record: obs_labels[int(record["row_index"])]
        print(f"[labels] {dataset_name}: {label_key} ({len(set(obs_labels))} classes)", flush=True)
    else:
        label_of = lambda record: record["cell_type"]

    train_rows = np.asarray(
        [record["row_index"] for record in train_records],
        dtype=np.int64,
    )
    test_rows = np.asarray(
        [record["row_index"] for record in test_records],
        dtype=np.int64,
    )

    data = np.load(os.path.expandvars(dataset["embedding_path"]), allow_pickle=False)
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    obs_names = np.asarray(data["obs_names"], dtype=str)
    position = {name: i for i, name in enumerate(obs_names)} # look up for cell_id in embeddings

    print(f"[loaded] {dataset_name} train={train_rows.size} test={test_rows.size} features={adata.n_vars}", flush=True)

    def select(records, split):
        missing = [r["cell_id"] for r in records if str(r["cell_id"]) not in position]
        if missing:
            raise ValueError(f"{dataset_name} {split}: {len(missing)} manifest cells "
                             f"have no embedding (e.g. {missing[:3]})")

        # select embeddings in the order of manifest records
        return embeddings[[position[str(r["cell_id"])] for r in records]]

    train_features = select(train_records, "train")
    test_features = select(test_records, "test")

    encoder = LabelEncoder()
    train_labels = encoder.fit_transform(
        [label_of(record) for record in train_records]
    )
    test_labels = encoder.transform(
        [label_of(record) for record in test_records]
    )
    set_seed(int(config.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history_path = Path(config["output_path"]).parent / f"{dataset_name}_history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[train] linear probe {dataset_name} ({device})", flush=True)
    metrics = train_linear_head(
        torch.from_numpy(train_features),
        torch.from_numpy(train_labels).long(),
        torch.from_numpy(test_features),
        torch.from_numpy(test_labels).long(),
        device,
        config,
        history_path,
        dataset_name,
    )
    return {
        "accuracy": metrics["test_accuracy"],
        "f1_macro": metrics["test_macro_f1"],
        "num_train_cells": int(train_rows.size),
        "num_test_cells": int(test_rows.size),
        "num_classes": int(encoder.classes_.size),
        "embedding_dim": int(embeddings.shape[1]),
        "num_epochs": metrics["num_epochs"],
    }


def run(config, output_path=None):
    results = {}
    rows = []
    for dataset in config["datasets"]:
        result = evaluate_dataset(config, dataset)
        results[dataset["name"]] = result
        print(f"[metrics] {dataset['name']}: {json.dumps(result, sort_keys=True)}")
        for metric in ("accuracy", "f1_macro"):
            rows.append(
                {
                    "model": config.get("model", "scbasset"),
                    "model_label": config.get("model_label", "scBasset"),
                    "dataset": dataset["name"],
                    "metric": metric,
                    "value": result[metric],
                }
            )
    output_path = Path(output_path or config["output_path"])
    write_csv(
        output_path,
        rows,
        ["model", "model_label", "dataset", "metric", "value"],
    )
    return {"output_path": str(output_path), "datasets": results}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Linear-probe cell-type classification on frozen embeddings.",
    )
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).with_name("supervised_fine_tune_cell_type.yaml")
        ),
        help="SFT evaluation YAML path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV override.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(run(load_config(args.config), args.output), indent=2))


if __name__ == "__main__":
    main()
