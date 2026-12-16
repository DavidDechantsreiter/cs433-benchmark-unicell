"""Zero-shot scIB and SFT bar plots (HDMA on cell_type_L2, mBDRC), as in the report.

A few key metrics, bar plots, HDMA and mBDRC in the same subplot. Drawn with Hang's
plot_sft_cell_type_annotation.draw_metric and plot_utils (style, colours by model key, bold UniCell values, shared
legend).

Data (rows taken as they are, no recomputation):
  zero-shot: baseline_numbers/zero_shot_integration_with_unicell.csv (EpiAgent, PCA, PeakVI, UniCell)
             + scBasset, EpiFoundation HDMA/mBDRC rows from zero_shot_integration.csv (both scored on cell_type_L2)
  SFT:       baseline_numbers/sft_cell_type_with_unicell.csv (PCA + MLP, EpiAgent, UniCell)
             + scBasset, EpiFoundation HDMA/mBDRC rows from sft_cell_type_annotation.csv (linear head, cell_type_L2)

    python benchmark/reproduce/scbasset/plot_bars.py --out-dir results/bars
    # replace the scBasset rows with a fresh run's metrics (e.g. the smoke test):
    python benchmark/reproduce/scbasset/plot_bars.py --out-dir out/ \
        --scbasset-zero-shot <zero_shot/plot_metrics.csv> --scbasset-sft <sft/plot_metrics.csv>
"""
import argparse
import sys
from pathlib import Path

PLOT = Path(__file__).resolve().parents[2] / "unicell_mae_atac" / "plot"
sys.path.insert(0, str(PLOT))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from plot_sft_cell_type_annotation import draw_metric  # noqa: E402
from plot_utils import BASELINE_DIR, add_panel_label, apply_plot_style  # noqa: E402

OUT = Path(".")                                   # set from --out-dir in main()
DATASETS = ["hdma", "mbdrc"]
DATASET_LABELS = {"hdma": "HDMA", "mbdrc": "mBDRC"}
# fitted per dataset first, then pretrained foundation models, ours last (as in Hang's scripts)
MODEL_ORDER = ["pca", "peakvi", "scbasset", "epiagent", "epifoundation", "unicell"]
FITTED = {"pca", "peakvi", "scbasset"}           # same set and "*" convention as plot_zero_shot_integration.py
OURS_LABEL = "UniCell (ours)"
PANEL_W, PANEL_H = 4.3, 4.0                       # same panel size in every figure

ZERO_SHOT_AGGREGATES = [("bio_conservation", "Bio conservation"), ("batch_correction", "Batch correction"),
                        ("total", "Total")]
ZERO_SHOT_KEY = [("leiden_nmi", "NMI"), ("leiden_ari", "ARI"), ("silhouette_label", "Cell-type ASW"),
                 ("ilisi", "iLISI")]
SFT = [("accuracy", "Accuracy"), ("f1_macro", "F1 Macro")]


def load(new_csv, old_csv, old_models, scbasset_csv=None):
    new = pd.read_csv(BASELINE_DIR / new_csv)
    old = pd.read_csv(BASELINE_DIR / old_csv)
    old = old[old["model"].isin(old_models) & old["dataset"].isin(DATASETS)]
    if scbasset_csv:                                   # fresh scBasset rows replace the shipped ones
        fresh = pd.read_csv(scbasset_csv)
        fresh = fresh[fresh["dataset"].isin(DATASETS)]
        old = pd.concat([old[old["model"] != "scbasset"], fresh[old.columns.intersection(fresh.columns)]],
                        ignore_index=True)
    data = pd.concat([new, old], ignore_index=True)
    data = data[data["dataset"].isin(DATASETS)].copy()
    dup = data.duplicated(["model", "dataset", "metric"])
    assert not dup.any(), f"duplicate rows:\n{data[dup]}"
    data.loc[data["model"] == "unicell", "model_label"] = OURS_LABEL
    return data


def figure(data, metrics, out_name, footnote=None):
    data = data[data["metric"].isin([m for m, _ in metrics])].copy()
    args = argparse.Namespace(model_order=MODEL_ORDER, group_width=0.84, annotated_models={"unicell"},
                              y_limits=(0, 1), dataset_order=DATASETS, dataset_labels=DATASET_LABELS)
    fig, axes = plt.subplots(1, len(metrics), figsize=(PANEL_W * len(metrics), PANEL_H), squeeze=False)
    axes = axes[0]
    for i, (ax, (metric, title)) in enumerate(zip(axes, metrics)):
        draw_metric(ax, data, metric, title, args)
        ax.tick_params(axis="x", labelrotation=0)      # two short dataset names: no rotation needed
        for text in ax.texts:                          # UniCell value labels: fit inside one bar width
            text.set_fontsize(7)
        if i:
            ax.set_ylabel("")
        add_panel_label(ax, chr(ord("a") + i))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.16, wspace=0.25)
    if footnote:
        # start the note where panel a's y-axis label starts, so it never widens the saved (tight) figure
        fig.canvas.draw()
        left = axes[0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0
        fig.text(left, -0.03, footnote, ha="left", va="top", fontsize=8, color="#555555")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out_name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / out_name}.pdf/.png")


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scbasset-zero-shot", help="plot_metrics.csv of zero_shot_evaluation.py (replaces scBasset rows)")
    p.add_argument("--scbasset-sft", help="plot_metrics.csv of supervised_fine_tune_cell_type.py (replaces scBasset rows)")
    args = p.parse_args()
    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    apply_plot_style()
    zs = load("zero_shot_integration_with_unicell.csv", "zero_shot_integration.csv", {"scbasset", "epifoundation"},
              args.scbasset_zero_shot)
    zs.loc[zs["model"].isin(FITTED), "model_label"] += "*"
    note = "* Fitted on each dataset. HDMA: L2 annotation, scored within each organ and averaged."
    figure(zs, ZERO_SHOT_AGGREGATES, "zero_shot_scib_aggregates", note)          # main figure
    figure(zs, ZERO_SHOT_KEY, "zero_shot_scib_key_metrics", note)                # supplement

    sft = load("sft_cell_type_with_unicell.csv", "sft_cell_type_annotation.csv", {"scbasset", "epifoundation"},
               args.scbasset_sft)
    figure(sft, SFT, "sft_cell_type", "HDMA: L2 annotation.")

    zs.to_csv(OUT / "zero_shot_combined.csv", index=False)
    sft.to_csv(OUT / "sft_combined.csv", index=False)


if __name__ == "__main__":
    main()
