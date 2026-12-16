import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.unicell_mae_atac.config import load_eval_config
from benchmark.unicell_mae_atac.evaluation_utils import (
    classification_metrics,
    collate_cell_records,
    extract_embeddings,
    load_checkpoint,
    load_encoder,
    move_batch,
    prepare_supervised_fine_tune_cell_type_suite,
    read_json,
    read_jsonl,
    set_seed,
    write_csv,
    write_json,
)


def encode_labels(records, class_to_id):
    return torch.tensor(
        [class_to_id[record["cell_type"]] for record in records],
        dtype=torch.long,
    )


def load_dataset_splits(manifest):
    return {
        split: read_jsonl(manifest["splits"][split])
        for split in ("train", "test")
    }


def score_head(head, features, labels, device):
    head.eval()
    with torch.inference_mode():
        logits = head(features.to(device))
        predictions = torch.argmax(logits, dim=-1).cpu().tolist()
    return classification_metrics(labels.tolist(), predictions)


def train_linear_head(
    train_features,
    train_labels,
    test_features,
    test_labels,
    device,
    config,
    history_path,
    dataset_name,
):
    num_epochs = int(config.get("num_epochs", 100))
    batch_size = int(config.get("batch_size", 256))
    learning_rate = float(config.get("classifier_head_lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    log_steps = int(config.get("log_steps", 10))
    if min(num_epochs, batch_size, log_steps) < 1:
        raise ValueError(
            "epochs, batch size, and logging interval must be positive"
        )
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError(
            "learning rate must be positive and weight decay nonnegative"
        )

    num_classes = int(train_labels.max().item()) + 1
    head = nn.Linear(train_features.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    steps_per_epoch = (train_features.shape[0] + batch_size - 1) // batch_size
    total_steps = steps_per_epoch * num_epochs
    global_step = 0
    test_metrics = None

    with history_path.open("w", encoding="utf-8") as history_file:
        for epoch in range(num_epochs):
            head.train()
            order = torch.randperm(train_features.shape[0])
            for step_index, start in enumerate(
                range(0, order.numel(), batch_size),
                start=1,
            ):
                indices = order[start:start + batch_size]
                features = train_features[indices].to(device)
                labels = train_labels[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(features), labels)
                loss.backward()
                gradient_norm = torch.linalg.vector_norm(
                    torch.stack(
                        [
                            parameter.grad.detach().norm(2)
                            for parameter in head.parameters()
                            if parameter.grad is not None
                        ]
                    )
                )
                optimizer.step()

                batch_cells = indices.numel()
                global_step += 1
                step_result = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "step_in_epoch": step_index,
                    "num_step_cells": batch_cells,
                    "train_loss": float(loss.detach()),
                    "classifier_head_lr": learning_rate,
                    "gradient_norm": float(gradient_norm),
                }
                if global_step % log_steps == 0 or global_step == total_steps:
                    test_metrics = score_head(
                        head,
                        test_features,
                        test_labels,
                        device,
                    )
                    step_result.update(
                        {
                            "test_accuracy": test_metrics["accuracy"],
                            "test_macro_f1": test_metrics["macro_f1"],
                        }
                    )
                    print(
                        f"SFT linear probe dataset={dataset_name} "
                        f"step={global_step}/{total_steps} "
                        f"loss={float(loss.detach()):.6f} "
                        f"accuracy={test_metrics['accuracy']:.6f} "
                        f"macro_f1={test_metrics['macro_f1']:.6f}",
                        flush=True,
                    )
                    head.train()
                history_file.write(json.dumps(step_result) + "\n")
                history_file.flush()

    return {
        "fine_tuning_step": global_step,
        "total_steps": total_steps,
        "num_epochs": num_epochs,
        "steps_per_epoch": steps_per_epoch,
        "precision": "float32",
        "micro_batch_size": batch_size,
        "grad_accum_steps": 1,
        "effective_batch_size": batch_size,
        "encoder_lr": 0.0,
        "classifier_head_lr": learning_rate,
        "weight_decay": weight_decay,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
    }


def build_random_encoder(config):
    from omegaconf import OmegaConf

    from models.epiagent_borzoi.modeling_epiagent import EpiAgentPretrainModel

    checkpoint = load_checkpoint(config["checkpoint_path"])
    model_config = OmegaConf.create(checkpoint["config"]["model"])
    architecture_checkpoint_step = int(checkpoint["global_step"])
    del checkpoint
    encoder = EpiAgentPretrainModel(model_config)
    device = torch.device(config.get("runtime", {}).get("device", "cuda"))
    encoder.to(device)
    encoder.embedder.prepare_gpu_lookup(device)
    return encoder, model_config, architecture_checkpoint_step, device


def score_scratch_model(encoder, head, records, labels, device, config, seed):
    encoder.eval()
    head.eval()
    predictions = []
    batch_size = int(config.get("inference_batch_size", 64))
    max_tokens = int(config.get("max_accessible_tokens", 8190))
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = move_batch(
                collate_cell_records(
                    records[start:start + batch_size],
                    max_accessible_tokens=max_tokens,
                    seed=int(seed) + start,
                ),
                device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                embeddings = encoder.extract_representation(batch)
            logits = head(embeddings.float())
            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return classification_metrics(labels.tolist(), predictions)


def train_scratch_model(
    encoder,
    model_config,
    train_records,
    train_labels,
    test_records,
    test_labels,
    device,
    config,
    history_path,
    dataset_name,
    seed,
):
    num_epochs = int(config.get("num_epochs", 100))
    batch_size = int(config.get("batch_size", 16))
    encoder_lr = float(config.get("encoder_lr", 1.0e-4))
    head_lr = float(config.get("classifier_head_lr", 1.0e-3))
    weight_decay = float(config.get("weight_decay", 0.01))
    grad_clip_norm = float(config.get("grad_clip_norm", 1.0))
    log_steps = int(config.get("log_steps", 10))
    max_tokens = int(config.get("max_accessible_tokens", 8190))
    if min(num_epochs, batch_size, log_steps, max_tokens) < 1:
        raise ValueError(
            "epochs, batch size, logging interval, and token limit must be positive"
        )
    if min(encoder_lr, head_lr, grad_clip_norm) <= 0 or weight_decay < 0:
        raise ValueError(
            "learning rates and gradient clipping must be positive, and weight "
            "decay nonnegative"
        )
    num_classes = int(train_labels.max().item()) + 1
    head = nn.Linear(int(model_config.embedding_dim), num_classes).to(device)
    encoder_parameters = [
        parameter for parameter in encoder.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": encoder_lr},
            {"params": head.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
    global_step = 0
    with history_path.open("w", encoding="utf-8") as history_file:
        for epoch in range(num_epochs):
            encoder.train()
            head.train()
            order = torch.randperm(len(train_records))
            for start in range(0, order.numel(), batch_size):
                indices = order[start:start + batch_size]
                batch_records = [train_records[index] for index in indices.tolist()]
                batch = move_batch(
                    collate_cell_records(
                        batch_records,
                        max_accessible_tokens=max_tokens,
                        seed=int(seed) + global_step,
                    ),
                    device,
                )
                labels = train_labels[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    embeddings = encoder.extract_representation(batch)
                loss = F.cross_entropy(head(embeddings.float()), labels)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    [*encoder_parameters, *head.parameters()],
                    grad_clip_norm,
                )
                optimizer.step()
                global_step += 1
                if global_step % log_steps == 0:
                    step_result = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "train_loss": float(loss.detach()),
                        "gradient_norm": float(gradient_norm),
                    }
                    history_file.write(json.dumps(step_result) + "\n")
                    history_file.flush()
                    print(
                        f"Scratch SFT dataset={dataset_name} "
                        f"epoch={epoch + 1}/{num_epochs} step={global_step} "
                        f"loss={float(loss.detach()):.6f}",
                        flush=True,
                    )

    test_metrics = score_scratch_model(
        encoder,
        head,
        test_records,
        test_labels,
        device,
        config,
        seed,
    )
    return {
        "training_mode": "scratch_full_fine_tune",
        "encoder_frozen": False,
        "pretrained_weights_loaded": False,
        "fine_tuning_step": global_step,
        "num_epochs": num_epochs,
        "micro_batch_size": batch_size,
        "encoder_lr": encoder_lr,
        "classifier_head_lr": head_lr,
        "weight_decay": weight_decay,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
    }


def train_dataset(config, dataset_name, manifest, output_dir):
    task_config = {
        **config.get("data", {}),
        **config.get("supervised_fine_tune_cell_type", {}),
    }
    seed = int(task_config.get("seed", 42))
    set_seed(seed)
    splits = load_dataset_splits(manifest)
    train_records = splits["train"]
    test_records = splits["test"]
    if not train_records or not test_records:
        raise ValueError(f"{dataset_name} has an empty data split")
    classes = sorted(set(record["cell_type"] for record in train_records))
    class_to_id = {label: index for index, label in enumerate(classes)}
    unseen = sorted(
        {
            record["cell_type"]
            for record in test_records
            if record["cell_type"] not in class_to_id
        }
    )
    if unseen:
        raise ValueError(
            f"{dataset_name} has labels absent from train split: {unseen}"
        )

    encoder, model_config, checkpoint, device = load_encoder(
        config["checkpoint_path"],
        config.get("checkpoint_state", "model"),
        config.get("runtime", {}).get("device", "cuda"),
    )
    encoder.requires_grad_(False)
    embedding_batch_size = int(task_config.get("embedding_batch_size", 64))
    max_tokens = int(task_config.get("max_accessible_tokens", 8190))
    if embedding_batch_size < 1:
        raise ValueError("embedding batch size must be positive")

    features = {}
    for split, records in splits.items():
        print(
            f"Linear probe dataset={dataset_name} extracting={split} "
            f"cells={len(records)}",
            flush=True,
        )
        features[split] = torch.from_numpy(
            extract_embeddings(
                encoder,
                records,
                device,
                batch_size=embedding_batch_size,
                max_accessible_tokens=max_tokens,
                seed=seed,
            )
        )
    embedding_dim = int(model_config.embedding_dim)
    if any(value.shape[1] != embedding_dim for value in features.values()):
        raise ValueError("extracted embedding dimension does not match the model")
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    labels = {
        split: encode_labels(records, class_to_id)
        for split, records in splits.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "training_history.json"
    training_metrics = train_linear_head(
        features["train"],
        labels["train"],
        features["test"],
        labels["test"],
        device,
        task_config,
        history_path,
        dataset_name,
    )
    result = {
        "training_mode": "linear_probe",
        "encoder_frozen": True,
        "pretrained_checkpoint_step": int(checkpoint["global_step"]),
        "embedding_precision": "bfloat16",
        "probe_precision": "float32",
        "embedding_batch_size": embedding_batch_size,
        **training_metrics,
        "num_classes": len(classes),
        "num_train_cells": len(train_records),
        "num_test_cells": len(test_records),
    }
    write_json(output_dir / "metrics.json", result)
    return result


def train_scratch_dataset(config, dataset_name, manifest, output_dir):
    task_config = {
        **config.get("data", {}),
        **config.get("supervised_fine_tune_cell_type", {}).get("scratch", {}),
    }
    seed = int(task_config.get("seed", 42))
    set_seed(seed)
    splits = load_dataset_splits(manifest)
    train_records = splits["train"]
    test_records = splits["test"]
    if not train_records or not test_records:
        raise ValueError(f"{dataset_name} has an empty data split")
    classes = sorted(set(record["cell_type"] for record in train_records))
    class_to_id = {label: index for index, label in enumerate(classes)}
    unseen = sorted(
        {
            record["cell_type"]
            for record in test_records
            if record["cell_type"] not in class_to_id
        }
    )
    if unseen:
        raise ValueError(
            f"{dataset_name} has labels absent from train split: {unseen}"
        )
    labels = {
        split: encode_labels(records, class_to_id)
        for split, records in splits.items()
    }
    (
        encoder,
        model_config,
        architecture_checkpoint_step,
        device,
    ) = build_random_encoder(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = train_scratch_model(
        encoder,
        model_config,
        train_records,
        labels["train"],
        test_records,
        labels["test"],
        device,
        task_config,
        output_dir / "training_history.json",
        dataset_name,
        seed,
    )
    result.update(
        {
            "architecture_checkpoint_step": architecture_checkpoint_step,
            "num_classes": len(classes),
            "num_train_cells": len(train_records),
            "num_test_cells": len(test_records),
        }
    )
    write_json(output_dir / "metrics.json", result)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def prepare_data(config):
    return prepare_supervised_fine_tune_cell_type_suite(config)


def run_task(config):
    suite = read_json(
        Path(config["eval_data_root"])
        / "supervised_fine_tune_cell_type"
        / "suite_manifest.json"
    )
    output_root = Path(config["eval_cache"]) / "supervised_fine_tune_cell_type"
    summary_path = output_root / "suite_metrics.json"
    datasets = {}
    scratch_datasets = {}
    run_scratch = bool(
        config.get("supervised_fine_tune_cell_type", {}).get(
            "run_scratch_baseline",
            False,
        )
    )
    for record in suite["datasets"]:
        manifest = read_json(record["manifest_path"])
        datasets[record["name"]] = train_dataset(
            config,
            record["name"],
            manifest,
            output_root / record["name"],
        )
        if run_scratch:
            scratch_datasets[record["name"]] = train_scratch_dataset(
                config,
                record["name"],
                manifest,
                output_root / record["name"] / "scratch",
            )
    summary = {
        "task": "supervised_fine_tune_cell_type",
        "checkpoint": config["checkpoint_path"],
        "checkpoint_state": config.get("checkpoint_state", "model"),
        "datasets": datasets,
        "scratch_datasets": scratch_datasets,
    }
    write_json(summary_path, summary)
    plot_rows = []
    for dataset, result in datasets.items():
        for source_metric, plot_metric in (
            ("test_accuracy", "accuracy"),
            ("test_macro_f1", "f1_macro"),
        ):
            plot_rows.append(
                {
                    "model": "unicell",
                    "model_label": "UniCell",
                    "dataset": dataset,
                    "metric": plot_metric,
                    "value": result[source_metric],
                }
            )
    for dataset, result in scratch_datasets.items():
        for source_metric, plot_metric in (
            ("test_accuracy", "accuracy"),
            ("test_macro_f1", "f1_macro"),
        ):
            plot_rows.append(
                {
                    "model": "unicell_scratch",
                    "model_label": "UniCell (scratch)",
                    "dataset": dataset,
                    "metric": plot_metric,
                    "value": result[source_metric],
                }
            )
    write_csv(
        output_root / "plot_metrics.csv",
        plot_rows,
        ["model", "model_label", "dataset", "metric", "value"],
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run supervised UniCell-MAE cell-type linear probing.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("unicell_mae_eval.yaml")),
        help="Evaluation YAML path.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_eval_config(args.config)
    prepare_data(config)
    print(json.dumps(run_task(config), indent=2))


if __name__ == "__main__":
    main()
