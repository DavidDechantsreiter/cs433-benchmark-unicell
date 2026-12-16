import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar

from plot_utils import (
    BASELINE_DIR,
    FIGURE_DIR,
    apply_plot_style,
    load_plot_metrics,
    ordered_values,
    save_figure,
)

# plot metric name -> (table title, column group)
METRICS = {
    "isolated_labels": ("Isolated\nlabels", "Bio conservation"),
    "leiden_nmi": ("Leiden\nNMI", "Bio conservation"),
    "leiden_ari": ("Leiden\nARI", "Bio conservation"),
    "silhouette_label": ("Silhouette\nlabel", "Bio conservation"),
    "clisi": ("cLISI", "Bio conservation"),
    "bras": ("BRAS", "Batch correction"),
    "ilisi": ("iLISI", "Batch correction"),
    "kbet": ("KBET", "Batch correction"),
    "graph_connectivity": ("Graph\nconnectivity", "Batch correction"),
    "batch_correction": ("Batch\ncorrection", "Aggregate score"),
    "bio_conservation": ("Bio\nconservation", "Aggregate score"),
    "total": ("Total", "Aggregate score"),
}
DATASET_TITLES = {
    "buenrostro": "Buenrostro2018",
    "kanemaru": "Kanemaru2023",
    "li2023b": "Li2023b",
    "hdma": "HDMA (L2 cell types, mean over 12 organs)",
    "mbdrc": "mBDRC",
}
# baselines fitted on each evaluated dataset
FITTED_MODELS = {"pca", "peakvi", "scbasset"}


# layout of scib_metrics Benchmarker.plot_results_table with viridis colors (circles normalized within each column)
def plot_scib_table(table, title, output_path):
    table = table.sort_values("total", ascending=False)
    table.insert(0, "Method", table.index)
    definitions = [ColumnDefinition("Method", width=1.8, textprops={"ha": "left", "weight": "bold"})]
    aggregate = [name for name, (_, group) in METRICS.items() if group == "Aggregate score"]
    circles = [name for name in METRICS if name not in aggregate]
    for name in circles:
        # a column with identical values carries no ranking: mid color instead of the colormap minimum
        varied = table[name].nunique() > 1
        definitions.append(ColumnDefinition(
            name,
            title=METRICS[name][0],
            textprops={"ha": "center", "bbox": {"boxstyle": "circle", "pad": 0.35}},
            cmap=normed_cmap(table[name], cmap=plt.cm.viridis, num_stds=2.5) if varied else lambda value: plt.cm.viridis(0.5),
            group=METRICS[name][1],
            formatter="{:.2f}",
        ))
    for index, name in enumerate(aggregate):
        definitions.append(ColumnDefinition(
            name,
            title=METRICS[name][0],
            plot_fn=bar,
            plot_kw={"cmap": plt.cm.viridis, "plot_bg_bar": False, "annotate": True, "height": 0.6, "formatter": "{:.2f}"},
            group=METRICS[name][1],
            border="left" if index == 0 else None,
        ))
    fig, ax = plt.subplots(figsize=(16, 1.8 + 0.8 * len(table)))
    Table(
        table,
        cell_kw={"linewidth": 0, "edgecolor": "k"},
        column_definitions=definitions,
        ax=ax,
        row_dividers=True,
        footer_divider=True,
        textprops={"fontsize": 10, "ha": "center"},
        row_divider_kw={"linewidth": 1, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 1, "linestyle": "-"},
        column_border_kw={"linewidth": 1, "linestyle": "-"},
        index_col="Method",
    ).autoset_fontcolors(colnames=circles)
    ax.set_title(title, fontsize=12, loc="left")
    fig.text(0.01, 0.0, "* Fitted on each evaluated dataset", ha="left", va="top", fontsize=8, color="#555555")
    print(f"Saved {save_figure(fig, output_path)}")


def main():
    parser = argparse.ArgumentParser(description="Plot one scIB zero-shot integration table per dataset.")
    parser.add_argument("--input", type=Path, default=BASELINE_DIR / "zero_shot_integration.csv", help="Baseline long-format metric CSV.")
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR, help="Directory of zero_shot_integration_<dataset>.pdf.")
    parser.add_argument(
        "--eval-cache-dir",
        type=Path,
        default=Path("/capstor/scratch/cscs/guohang/eval_cache/eval_suite/unicell_mae_scaling_frag500_tss4_frip0.2_friv0.4_ns4_step20k_hdmaL2"),
        help="Eval-cache root or zero-shot task directory.",
    )
    args = parser.parse_args()
    apply_plot_style()
    data = load_plot_metrics(args.input, args.eval_cache_dir, "zero_shot", {"model", "model_label", "dataset", "metric", "value"})
    data.loc[data["model"] == "unicell", "model_label"] = "UniCell (ours)"
    data.loc[data["model"].isin(FITTED_MODELS), "model_label"] += "*"
    evaluated = data.loc[data["_metric_source"] == "evaluation", "dataset"]
    for dataset in ordered_values(evaluated.drop_duplicates(), list(DATASET_TITLES)):
        block = data.loc[data["dataset"] == dataset]
        table = block.pivot(index="model_label", columns="metric", values="value")[list(METRICS)]
        assert not table.isna().any().any(), dataset
        plot_scib_table(table, f"{DATASET_TITLES.get(dataset, dataset)}, batch = sample", args.output_dir / f"zero_shot_integration_{dataset}.pdf")


if __name__ == "__main__":
    main()
