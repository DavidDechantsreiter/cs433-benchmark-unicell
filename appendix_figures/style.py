"""Shared style of the report's figures: drawn at the paper's \\textwidth (IEEEtran, 516 pt) with 7 pt text, so they
are placed at 100% scale. Colours are Hang Guo's METHOD_COLORS (benchmark/unicell_mae_atac/plot/plot_utils.py) and,
for kNN, those of the fig4 scripts (plot_fig4b.KNN_COLORS, plot_fig4c.MARKERS).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_PT = 516.0
W = TEXTWIDTH_PT / 72.27                     # figure width in inches

FS, FS_LETTER, LW, TICK = 7, 8, 0.6, 2.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.title_fontsize": FS, "figure.titlesize": FS,
    "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.minor.width": LW,
    "ytick.minor.width": LW, "xtick.major.size": TICK, "ytick.major.size": TICK, "xtick.minor.size": 0,
    "ytick.minor.size": 0, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 4, "axes.labelpad": 2,
    "legend.frameon": False, "legend.handlelength": 1.0, "legend.handleheight": 0.8, "legend.columnspacing": 1.2,
    "legend.handletextpad": 0.4, "lines.linewidth": LW, "patch.linewidth": 0,
    "errorbar.capsize": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})

METHODS = {  # key: (label, colour), in drawing order
    "raw": ("Raw", "#9E9E9E"),
    "pca": ("PCA*", "#8C564B"),
    "peakvi": ("PeakVI*", "#66C2A5"),
    "scbasset": ("scBasset*", "#17BECF"),
    "knn50": ("kNN (k=50)*", "#F2CF73"),
    "knn200": ("kNN (k=200)*", "#E5A823"),
    "epiagent": ("EpiAgent", "#5AA469"),
    "epifoundation": ("EpiFoundation", "#6B7FD7"),
    "unicell": ("UniCell (ours)", "#D81B60"),
}
ORDER = list(METHODS)
NUMBERS = []          # every number drawn: figure, panel, dataset, method, metric, value, err_lo, err_hi, source


def record(fig, panel, dataset, method, metric, value, lo=None, hi=None, source=""):
    NUMBERS.append(dict(figure=fig, panel=panel, dataset=dataset, method=METHODS[method][0], metric=metric,
                        value=value, err_lo=lo, err_hi=hi, source=str(source)))


def letter(fig, ax, s, dx=-0.32, dy=0.0):
    """Bold panel letter at the top-left of ax, dx inches left of the axes box."""
    bb = ax.get_position()
    fw, fh = fig.get_size_inches()
    fig.text(bb.x0 + dx / fw, bb.y1 + dy / fh, s, fontsize=FS_LETTER, fontweight="bold", ha="left", va="bottom")


def bars(ax, groups, vals, errs=None, group_labels=None, width=0.84, value_labels=True):
    """Grouped bars: vals[group][method] = value; errs[group][method] = (lo, hi) absolute bounds or None.
    Methods drawn in ORDER, only those present in a group, centred in the group."""
    for gi, g in enumerate(groups):
        ms = [m for m in ORDER if m in vals[g]]
        bw = width / len(ms)
        for mi, m in enumerate(ms):
            x = gi + (mi - (len(ms) - 1) / 2) * bw
            ax.bar(x, vals[g][m], bw * 0.92, color=METHODS[m][1], label=METHODS[m][0])
            if value_labels and m == "unicell":                  # bold UniCell value above its bar
                top = errs[g][m][1] if errs and errs.get(g, {}).get(m) is not None else vals[g][m]
                ax.text(x, top + 0.012, f"{vals[g][m]:.3f}", ha="center", va="bottom", fontweight="bold",
                        color=METHODS[m][1])
            if errs and errs.get(g, {}).get(m) is not None:
                lo, hi = errs[g][m]
                ax.errorbar(x, vals[g][m], yerr=[[vals[g][m] - lo], [hi - vals[g][m]]], fmt="none",
                            ecolor="#222222", elinewidth=LW, capthick=LW)
    ax.set_xticks(range(len(groups)), group_labels or groups)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(groups) - 0.45)


def shared_legend(fig, axes, y, ncol=None):
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    keys = [m for m in ORDER if METHODS[m][0] in seen]
    fig.legend([seen[METHODS[m][0]] for m in keys], [METHODS[m][0] for m in keys], loc="lower center",
               bbox_to_anchor=(0.5, y), ncol=ncol or len(keys))


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300)          # no bbox_inches: the size stays exactly W wide
    plt.close(fig)
    print(f"saved {out_dir / name}.pdf  ({fig.get_size_inches()[0]:.3f} x {fig.get_size_inches()[1]:.3f} in)")
