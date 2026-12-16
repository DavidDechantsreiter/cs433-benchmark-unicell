import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_utils import (
    BASELINE_DIR,
    FIGURE_DIR,
    add_panel_label,
    apply_plot_style,
    load_plot_metrics,
    method_palette,
    ordered_values,
    save_figure,
)


def draw_metric(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric: str,
    title: str,
    args: argparse.Namespace,
) -> None:
    methods = ordered_values(data["model"], args.model_order)
    colors = method_palette(methods)
    label_rows = data.drop_duplicates("model").set_index("model")["model_label"]
    centers = np.arange(len(args.dataset_order), dtype=float)
    bar_width = args.group_width / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * bar_width

    for method, offset in zip(methods, offsets):
        block = data.loc[(data["metric"] == metric) & (data["model"] == method)]
        values = block.set_index("dataset")["value"].reindex(args.dataset_order)
        bars = ax.bar(
            centers + offset,
            values,
            width=bar_width,
            color=colors[method],
            edgecolor="none",
            label=str(label_rows.loc[method]),
        )
        if method in args.annotated_models:
            ax.bar_label(
                bars,
                labels=[
                    f"{value:.3f}" if pd.notna(value) else ""
                    for value in values
                ],
                padding=2,
                fontsize=8,
                fontweight="bold",
                color=colors[method],
                clip_on=False,
            )

    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.set_ylim(args.y_limits)
    ax.set_xticks(
        centers,
        [args.dataset_labels[name] for name in args.dataset_order],
    )
    ax.tick_params(axis="x", labelrotation=25)


def build_figure(args: argparse.Namespace) -> None:
    apply_plot_style()
    data = load_plot_metrics(
        args.input,
        args.eval_cache_dir,
        args.eval_task_dir,
        args.expected_columns,
    )
    metric_names = {metric for metric, _ in args.metrics}
    data = data.loc[data["metric"].isin(metric_names)].copy()
    data.loc[data["model"] == "unicell", "model_label"] = args.ours_label
    evaluation_datasets = data.loc[
        data["_metric_source"] == "evaluation", "dataset"
    ].drop_duplicates()
    available_datasets = (
        evaluation_datasets
        if not evaluation_datasets.empty
        else data["dataset"].drop_duplicates()
    )
    args.dataset_order = ordered_values(available_datasets, args.dataset_order)
    data = data.loc[data["dataset"].isin(args.dataset_order)].copy()

    fig, axes = plt.subplots(1, 2, figsize=args.figure_size)
    for index, (ax, (metric, title)) in enumerate(zip(axes, args.metrics)):
        draw_metric(ax, data, metric, title, args)
        add_panel_label(ax, chr(ord("a") + index))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(args.legend_columns, len(labels)),
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(bottom=args.bottom_margin, wspace=args.width_space)
    saved_path = save_figure(fig, args.output)
    print(f"Saved {saved_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot supervised cell-type comparisons.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=BASELINE_DIR / "sft_cell_type_annotation.csv",
        help="Input long-format metric CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=FIGURE_DIR / "sft_cell_type_annotation.pdf",
        help="Output PDF path.",
    )
    parser.add_argument(
        "--eval-cache-dir",
        type=Path,
        default=(
            "/capstor/scratch/cscs/guohang/eval_cache/eval_suite/"
            "unicell_mae_atac_five_datasets_v2"
        ),
        help="Eval-cache root or supervised task directory.",
    )
    parser.set_defaults(
        eval_task_dir="supervised_fine_tune_cell_type",
        ours_label="UniCell (ours)",
        dataset_order=["buenrostro", "kanemaru", "li2023b", "hdma", "mbdrc"],
        dataset_labels={
            "buenrostro": "Buenrostro2018",
            "kanemaru": "Kanemaru2023",
            "li2023b": "Li2023b",
            "hdma": "HDMA",
            "mbdrc": "mBDRC",
        },
        model_order=[
            "pca",
            "epiagent",
            "borzoi",
            "pca_mlp",
            "chromfound",
            "cellcano_ours",
            "random",
            "unicell_scratch",
            "unicell",
        ],
        annotated_models={"unicell", "unicell_scratch"},
        metrics=[("accuracy", "Accuracy"), ("f1_macro", "F1 Macro")],
        expected_columns={"model", "model_label", "dataset", "metric", "value"},
        figure_size=(13.5, 4.6),
        group_width=0.84,
        y_limits=(0, 1),
        legend_columns=4,
        bottom_margin=0.24,
        width_space=0.22,
    )
    return parser.parse_args()


def main() -> None:
    build_figure(parse_args())


if __name__ == "__main__":
    main()
