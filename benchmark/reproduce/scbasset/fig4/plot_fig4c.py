"""Fig. 4c: plot the metrics CSV of prepare_fig4c.py, in the style of the scBasset paper's Fig. 4c.

left:  cell-type ASW (x) vs neighbour score at --k (y), all 62,055 regions
right: correlation per cell (x) vs per gene (y) against scVI RNA, promoter gene scores; each method as saved
       (UniCell as in panel b); the "(recomputed)" rows are left out
Hang's plot style (plot_utils: METHOD_COLORS, fonts, panel letter, legend below); marker shape per method too.
Methods in --transductive (trained on these cells) get a * in the legend; say what * means in the caption.

Run with .venv-baselines:
    python benchmark/reproduce/scbasset/fig4/plot_fig4c.py \
        --metrics /mlbio_scratch/dechants/outputs/fig4/c/pbmc10k/fig4c_metrics.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "unicell_mae_atac" / "plot"))
from plot_utils import METHOD_COLORS, add_panel_label, apply_plot_style, save_figure  # noqa: E402  (Hang's)
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_fig4b import KNN_COLORS, KNN_LABELS  # noqa: E402

apply_plot_style()
ORDER = ["raw", "scBasset", "PeakVI", "kNN-50", "kNN-200", "UniCell"]
KEYS = {"raw": "Raw", "scBasset": "scbasset", "PeakVI": "peakvi", "UniCell": "unicell"}   # METHOD_COLORS keys
LABELS = {"raw": "Raw", "UniCell": "UniCell (ours)", **KNN_LABELS}
MARKERS = {"raw": "s", "scBasset": "o", "PeakVI": "^", "kNN-10": "<", "kNN-50": "v", "kNN-200": "P",
           "UniCell": "D"}                                          # shape too, so it reads in greyscale
COLORS = {**{n: METHOD_COLORS.get(k) for n, k in KEYS.items()}, **KNN_COLORS}


def series(df, metric, k=None, rna_ref=None):
    sel = df.metric == metric
    if k is not None:
        sel &= df.k == k
    if rna_ref is not None:
        sel &= df.rna_ref == rna_ref
    return df[sel].set_index("method")["value"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", required=True, help="fig4c_metrics.csv from prepare_fig4c.py")
    p.add_argument("--k", type=int, default=50, help="neighbour-score k shown in the plot")
    p.add_argument("--methods", nargs="+", default=ORDER, help="methods drawn, in this order")
    p.add_argument("--transductive", nargs="*", default=["scBasset", "PeakVI", "kNN-10", "kNN-50", "kNN-200"])
    p.add_argument("--out", help="output figure (default: fig4c.pdf next to the CSV)")
    args = p.parse_args()

    df = pd.read_csv(args.metrics)
    df["calibration"] = df["calibration"].fillna("")
    df = df[~df["calibration"].str.contains("recomputed")]
    panels = [
        (series(df, "asw"), series(df, "neighbour_score", k=args.k),
         "Cell-type ASW", f"Neighbour score (k = {args.k})", "Cell-type structure"),
        (series(df, "per_cell_r", rna_ref="scvi"), series(df, "per_gene_r", rna_ref="scvi"),
         "Per-cell r (RNA, ATAC)", "Per-gene r (RNA, ATAC)", "Agreement with scVI RNA"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.4), gridspec_kw={"wspace": 0.45})
    shown = []
    for ax, (xs, ys, xlabel, ylabel, title) in zip(axes, panels):
        names = [n for n in args.methods if n in xs.index and n in ys.index]
        for n in names:
            ax.scatter(xs[n], ys[n], s=70, marker=MARKERS.get(n, "o"), color=COLORS.get(n),
                       edgecolor="white", linewidth=0.8, zorder=3)
            if n not in shown:
                shown.append(n)
        ax.margins(0.15)                                   # points never touch a spine
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_box_aspect(1)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    add_panel_label(axes[0], "c")

    handles = [Line2D([], [], linestyle="", marker=MARKERS.get(n, "o"), markersize=9,
                      markerfacecolor=COLORS.get(n), markeredgecolor="white",
                      label=LABELS.get(n, n) + ("*" if n in args.transductive else "")) for n in shown]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.24)                                        # as Hang's SFT figure: legend below

    out = Path(args.out) if args.out else Path(args.metrics).with_name("fig4c.pdf")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"[save] {save_figure(fig, out.with_suffix('.pdf'))} (+ .png)")   # Hang's saver (closes the figure)


if __name__ == "__main__":
    main()