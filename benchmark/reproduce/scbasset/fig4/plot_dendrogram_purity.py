"""Fig. 4a companion: one cluster_quality.py metric (default dendrogram purity) for several datasets side by side,
in Hang's SFT-figure style (benchmark/unicell_mae_atac/plot/plot_utils.py): datasets on the x axis, one bar per
method (mean +- sd over the sampled cell sets), UniCell's value annotated, shared legend below.

Datasets are the --summary arguments, in the order given (NAME=<prefix>_summary.csv from cluster_quality.py).
Each dataset's bars are centred on its tick, over the methods it has. Methods in --transductive are trained on
the evaluated data and get a * (as in the zero-shot table and Fig. 4c).

Run with .venv-baselines:
    python benchmark/reproduce/scbasset/fig4/plot_dendrogram_purity.py \
        --summary Buenrostro2018=/mlbio_scratch/dechants/outputs/results/panel_a/buenrostro/cluster_quality_summary.csv \
                  HDMA=/mlbio_scratch/dechants/outputs/results/panel_a/hdma_L2/cluster_quality_summary.csv \
        --out /mlbio_scratch/dechants/outputs/results/panel_a/dendrogram_purity.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "unicell_mae_atac" / "plot"))
from plot_utils import METHOD_COLORS, apply_plot_style, ordered_values, save_figure  # noqa: E402  (Hang's)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_fig4b import KNN_COLORS, KNN_LABELS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

KEYS = {"Raw": "Raw", "scBasset": "scbasset", "PeakVI": "peakvi", "UniCell MAE": "unicell", "UniCell": "unicell"}
LABELS = {"UniCell MAE": "UniCell (ours)", "UniCell": "UniCell (ours)"}
TITLES = {"dendrogram_purity": "Dendrogram purity", "ari": "ARI (k = no. of types)",
          "nmi": "NMI (k = no. of types)", "ari_k_range": "ARI (mean over k)"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", nargs="+", required=True, help="DATASET=path to cluster_quality_summary.csv")
    p.add_argument("--metric", default="dendrogram_purity", help=f"one of {list(TITLES)}")
    p.add_argument("--cells", default="sampled", help="'sampled' (mean +- sd over the samples) or 'all'")
    p.add_argument("--model-order", nargs="+", default=["Raw", "scBasset", "PeakVI", "kNN-200", "UniCell MAE", "UniCell"],
                   help="methods drawn, in this order (others in the summaries are left out)")
    p.add_argument("--transductive", nargs="*", default=["scBasset", "PeakVI", "kNN-10", "kNN-50", "kNN-200"])
    p.add_argument("--annotate", nargs="*", default=["UniCell MAE", "UniCell"], help="methods with values on bars")
    p.add_argument("--figure-size", nargs=2, type=float, default=(6.5, 4.6))
    p.add_argument("--group-width", type=float, default=0.84)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    apply_plot_style()
    frames = []
    for spec in args.summary:
        name, path = spec.split("=", 1)
        d = pd.read_csv(path)
        frames.append(d[d.cells == args.cells].assign(dataset=name))
    data = pd.concat(frames, ignore_index=True)
    datasets = list(dict.fromkeys(data.dataset))
    methods = [m for m in ordered_values(data.method, args.model_order) if m in args.model_order]
    width = args.group_width / len(methods)

    fig, ax = plt.subplots(figsize=args.figure_size)
    handles = {}
    for i, dataset in enumerate(datasets):
        block = data[data.dataset == dataset].set_index("method")
        present = [m for m in methods if m in block.index]
        offsets = (np.arange(len(present)) - (len(present) - 1) / 2) * width   # centred on the tick
        for m, offset in zip(present, offsets):
            mean, sd = block.loc[m, f"{args.metric}_mean"], block.loc[m, f"{args.metric}_sd"]
            colour = KNN_COLORS.get(m) or METHOD_COLORS.get(KEYS.get(m, m), "#555555")
            label = LABELS.get(m, KNN_LABELS.get(m, m)) + ("*" if m in args.transductive else "")
            handles[label] = ax.bar(i + offset, mean, width=width, color=colour, edgecolor="none")
            if args.cells == "sampled":
                ax.errorbar(i + offset, mean, yerr=sd, fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
            if m in args.annotate:
                top = mean + (sd if args.cells == "sampled" else 0)
                ax.text(i + offset, top + 0.02, f"{mean:.3f}", ha="center", va="bottom", fontsize=8,
                        fontweight="bold", color=colour)
    ax.set(title=TITLES.get(args.metric, args.metric), ylabel="Score", ylim=(0, 1))
    ax.set_xticks(range(len(datasets)), datasets)
    ax.tick_params(axis="x", labelrotation=25)
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.24)

    out = Path(args.out).with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"[save] {save_figure(fig, out)} (+ .png)")                       # Hang's saver (closes the figure)


if __name__ == "__main__":
    main()
