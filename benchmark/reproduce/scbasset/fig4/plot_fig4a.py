"""Fig. 4a: clustered heatmaps, raw vs denoised, on the same cells and marker peaks.

Every matrix file is an .npz with X (cells x peaks), obs_names, var_names. Matrices are aligned to
the ground truth by name, so row/column order in the files doesn't matter.

    python benchmark/reproduce/scbasset/fig4/plot_fig4a.py \
        --ground-truth /mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2/ground_truth.npz \
        --denoised scBasset=/mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2/scbasset_denoised.npz \
                   "UniCell MAE"=/mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2/unicell_denoised.npz \
        --n-cells 200 --max-types 10 \
        --out /mlbio_scratch/dechants/outputs/fig4/a/hdma_var_L2/fig4a.pdf

Each panel is clustered on its own (rows and columns, average linkage, euclidean, as seaborn's clustermap and the
paper), drawn straight into one figure in style (benchmark/unicell_mae_atac/plot/plot_utils.py). Values are min-max scaled
per panel to [0, 1] so binary and probability matrices share a colour scale. With --zscore each peak is
standardized across the plotted cells, clipped to +-2 and drawn on a diverging map centred at 0.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "unicell_mae_atac" / "plot"))
from plot_utils import apply_plot_style, save_figure  # noqa: E402  (Hang's style; selects the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402

apply_plot_style()
DEPTH_CMAP, Z_CMAP = "viridis", "RdBu_r"
S = 1.6           # layout scale: inches sized for Hang's 11 pt text (his figures are ~11-14 in wide)

Z_CLIP = 2.0


def load(path):
    z = np.load(path, allow_pickle=False)
    return pd.DataFrame(np.asarray(z["X"], dtype=np.float32),
                        index=z["obs_names"].astype(str), columns=z["var_names"].astype(str))


def sample_cells(labels, available, n_cells, max_types, seed):
    """Stratified sample: the max_types largest types (by size in the FULL data), about equal cells
    each, drawn only from cells that every matrix has."""
    rng = np.random.default_rng(seed)
    s = pd.Series(labels)
    present = set(s[available])
    types = [t for t in s.value_counts().index if t in present][:max_types]
    per = max(1, n_cells // len(types))
    idx = []
    for t in types:
        pool = np.flatnonzero((s.values == t) & available)
        idx.extend(rng.choice(pool, min(per, len(pool)), replace=False))
    return np.array(sorted(idx)), list(types)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground-truth", required=True)
    p.add_argument("--denoised", nargs="*", default=[], help='NAME=path.npz, e.g. scBasset=/.../x.npz')
    p.add_argument("--n-cells", type=int, default=200)
    p.add_argument("--max-types", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peak-label", default="Variable peaks", help="x-axis label")
    p.add_argument("--group-label", default="Cell type",
                   help='name of the label colour bar and legend, e.g. "Cell type (L2)" for HDMA')
    p.add_argument("--zscore", action="store_true",
                   help="standardize each peak (column) across the plotted cells before clustering: removes the "
                        "'generally open vs closed' stripes and shows how cells deviate per peak")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    z = np.load(args.ground_truth, allow_pickle=False)
    raw = load(args.ground_truth)
    labels, depth = z["labels"].astype(str), z["depth"]

    denoised = []
    for spec in args.denoised:
        name, path = spec.split("=", 1)
        m = load(path)
        missing_p = raw.columns.difference(m.columns)
        if len(missing_p):
            raise ValueError(f"{name}: missing {len(missing_p)} of the ground-truth peaks")
        denoised.append((name, m))

    # sample only from cells every matrix has (e.g. UniCell run on a subset of cells)
    available = np.ones(len(raw), dtype=bool)
    for name, m in denoised:
        available &= raw.index.isin(m.index)
    print(f"[cells] {available.sum():,} of {len(raw):,} cells present in all matrices")
    idx, types = sample_cells(labels, available, args.n_cells, args.max_types, args.seed)
    cells = raw.index[idx]
    lab = pd.Series(labels[idx], index=cells)
    dep = pd.Series(np.log10(np.maximum(depth[idx], 1)), index=cells)
    print(f"[cells] plotting {len(cells)} cells from {len(types)} types | {raw.shape[1]} peaks")

    panels = [("Raw", raw.loc[cells])] + [(name, m.loc[cells, raw.columns]) for name, m in denoised]

    # row colours: cell type + depth
    pal = dict(zip(types, sns.color_palette("tab20" if len(types) > 10 else "tab10", len(types))))
    dmin, dmax = dep.min(), dep.max()
    type_rgb = np.array([pal[t] for t in lab.values])                         # cells x 3
    depth_rgb = plt.get_cmap(DEPTH_CMAP)((dep.values - dmin) / (dmax - dmin + 1e-9))[:, :3]

    # layout in inches: per panel [row dendrogram | type | depth | heatmap], column dendrogram on top
    W_DEN, W_STRIP, GAP, W_HM, H_DEN, H_HM = (S * v for v in (0.22, 0.1, 0.03, 1.55, 0.18, 1.75))
    W_PANEL = W_DEN + 2 * W_STRIP + GAP + W_HM
    PANEL_GAP, W_KEY = S * 0.22, S * 1.75
    left, bottom, top = S * 0.15, S * 0.32, S * 0.3                                       # margins for labels and titles
    n = len(panels)
    fig_w = left + n * W_PANEL + (n - 1) * PANEL_GAP + S * 0.15 + W_KEY
    fig_h = bottom + H_HM + H_DEN + top
    fig = plt.figure(figsize=(fig_w, fig_h))

    def axes_in(x, y, w, h):                                                   # inches -> figure axes
        return fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])

    line = dict(color="#333333", linewidth=0.3)
    zlabel = " (z-scored)" if args.zscore else ""
    for i, (name, m) in enumerate(panels):
        v = m.values.astype(np.float64)
        if args.zscore:
            v = np.clip((v - v.mean(axis=0)) / (v.std(axis=0) + 1e-9), -Z_CLIP, Z_CLIP)
            colour = dict(cmap=Z_CMAP, vmin=-Z_CLIP, vmax=Z_CLIP)
        else:
            v = (v - v.min()) / (v.max() - v.min() + 1e-12)
            colour = dict(cmap="Blues", vmin=0, vmax=1)
        rows = linkage(v, method="average", metric="euclidean")                # as seaborn's clustermap
        cols = linkage(v.T, method="average", metric="euclidean")
        x0 = left + i * (W_PANEL + PANEL_GAP)
        x_hm = x0 + W_DEN + 2 * W_STRIP + GAP

        ax = axes_in(x0, bottom, W_DEN, H_HM)                                  # row dendrogram, root on the left
        r_order = dendrogram(rows, ax=ax, orientation="left", no_labels=True,
                             link_color_func=lambda _: line["color"])["leaves"]
        ax.set_ylim(10 * len(r_order), 0)                                      # first leaf at the top
        for c in ax.collections:
            c.set_linewidth(line["linewidth"])
        ax.axis("off")
        ax = axes_in(x_hm, bottom + H_HM, W_HM, H_DEN)                         # column dendrogram
        c_order = dendrogram(cols, ax=ax, orientation="top", no_labels=True,
                             link_color_func=lambda _: line["color"])["leaves"]
        for c in ax.collections:
            c.set_linewidth(line["linewidth"] * 0.6)
        ax.axis("off")

        for j, (rgb, tag) in enumerate([(type_rgb, "Type"), (depth_rgb, "Depth")]):
            ax = axes_in(x0 + W_DEN + j * W_STRIP, bottom, W_STRIP, H_HM)
            ax.imshow(rgb[r_order][:, None, :], aspect="auto", interpolation="nearest")
            ax.set_xticks([0], [tag] if i == 0 else [""], rotation=90)    # strips named once, on the first panel
            ax.tick_params(length=0, pad=2)
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        ax = axes_in(x_hm, bottom, W_HM, H_HM)
        ax.imshow(v[np.ix_(r_order, c_order)], aspect="auto", interpolation="nearest", rasterized=True,
                  **colour)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(args.peak_label + zlabel, labelpad=3)
        ax.set_title("UniCell (ours)" if name.startswith("UniCell") else name, pad=H_DEN * 72 + 4)                   # above the column dendrogram
        if i == 0:
            fig.text((x0 - S * 0.04) / fig_w, (bottom + H_HM / 2) / fig_h, "Cells", rotation=90,
                     ha="right", va="center")

    # key column, top-aligned with the heatmaps: value scale, depth scale, then the cell-type legend
    x_key = left + n * W_PANEL + (n - 1) * PANEL_GAP + S * 0.15
    BAR_W, BAR_H, STEP = S * 0.9, S * 0.07, S * 0.42
    y = bottom + H_HM + H_DEN - S * 0.12

    def scale(y_top, cmap, vmin, vmax, label, ticks, ticklabels=None):
        cax = axes_in(x_key, y_top - BAR_H, BAR_W, BAR_H)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), cax=cax,
                          orientation="horizontal", ticks=ticks)
        if ticklabels is not None:
            cb.set_ticklabels(ticklabels)
        cb.ax.tick_params(length=2, width=0.5, pad=1.5)
        cb.outline.set_linewidth(0.5)
        cb.ax.set_title(label, loc="left", pad=3)
        return y_top - STEP

    if args.zscore:
        y = scale(y, Z_CMAP, -Z_CLIP, Z_CLIP, "Accessibility (z)", [-Z_CLIP, 0, Z_CLIP],
                  [f"\u2212{Z_CLIP:g}", "0", f"{Z_CLIP:g}"])
    else:
        y = scale(y, "Blues", 0, 1, "Accessibility (scaled)", [0, 1])
    y = scale(y, DEPTH_CMAP, dmin, dmax, "Depth (open cCREs)", [dmin, dmax],
              [f"{10 ** dmin:,.0f}", f"{10 ** dmax:,.0f}"])
    handles = [Patch(color=c, label=t) for t, c in pal.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x_key / fig_w, (y + S * 0.08) / fig_h),
               title=args.group_label, alignment="left", handlelength=0.9, handleheight=0.9, borderpad=0)

    fig.text(0, 1, "a", fontsize=14, fontweight="bold", ha="left", va="top")      # panel letter, as add_panel_label
    out = Path(args.out)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"[save] {save_figure(fig, out.with_suffix('.pdf'))} (+ .png)")     # Hang's saver (closes the figure)


if __name__ == "__main__":
    main()
