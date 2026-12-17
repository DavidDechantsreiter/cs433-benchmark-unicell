"""Appendix Fig. A3: the three UniCell calibrations on Buenrostro2018 as heatmaps, plus the one difference the heatmaps
cannot show (the correlation of a cell's mean denoised value with its log10 sequencing depth).

Panels, left to right: UniCell's denoised probabilities under
    per-cCRE only   p = sigmoid(z - b_j)
    full            p = sigmoid(z - b_j - c_i)
    global          p = sigmoid(z - b_j - median_i c_i)    <- used for every number in the report
All three come from one file: denoise_unicell.py stores logits, ccre_offset and cell_constant separately, so the
panels share cells and cCREs and differ only in the calibration. Correlations use all denoised cells, not only the
~200 drawn. Layout follows plot_fig4a.py (same linkage, strips, colour scales).

Inputs (tier 3: the UniCell file needs the UniCell model, see README):
    --ground-truth  Buenrostro2018 ground_truth.npz from select_variable_peaks.py
    --unicell       unicell_denoised.npz from denoise_unicell.py --calibration global
Writes figA3_calibration.{pdf,png} into --out-dir.

    python appendix_figures/figA3_calibration.py --ground-truth <buenrostro_var>/ground_truth.npz \
        --unicell <global>/unicell_denoised.npz --out-dir <dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark/unicell_mae_atac/plot"))
from plot_utils import apply_plot_style  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

apply_plot_style()
FS = 7
plt.rcParams.update({k: FS for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
                                     "ytick.labelsize", "legend.fontsize", "legend.title_fontsize")})
DEPTH_CMAP = "viridis"
N_CELLS, MAX_TYPES, SEED = 200, 10, 0
W = 516.0 / 72.27                                         # report \textwidth in inches
CALS = [("per-cCRE only", "#9E9E9E"), ("full ($c_i$)", "#6B7FD7"), ("global ($\\tilde{c}$)", "#D81B60")]


def figure_a3(gt_path, unicell_path, out_dir):
    gt = np.load(gt_path, allow_pickle=False)
    z = np.load(unicell_path, allow_pickle=False)
    logits, off, c = z["logits"], z["ccre_offset"], z["cell_constant"]
    names = z["obs_names"].astype(str)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    mats = [sig(logits - off), sig(logits - off - c[:, None]), sig(logits - off - float(np.median(c)))]
    for (l, _), m in zip(CALS, mats):
        print(f"[{l}] mean p {m.mean():.3f}, frac > 0.5 {(m > 0.5).mean():.3%}")

    # correlations with depth, over every denoised cell
    dmap = dict(zip(gt["obs_names"].astype(str), gt["depth"]))
    ld_all = np.log10(np.maximum(np.array([dmap[n] for n in names], float), 1))
    rs = [float(np.corrcoef(m.mean(axis=1), ld_all)[0, 1]) for m in mats]
    print(f"[depth] {len(names)} cells, r(c_i, log depth) {np.corrcoef(c, ld_all)[0, 1]:+.3f}; "
          "r(mean denoised, log depth): " + ", ".join(f"{l.split(' ')[0]} {r:+.3f}" for (l, _), r in zip(CALS, rs)))

    # the cells to draw: stratified, from those the denoised file has
    labels, depth = gt["labels"].astype(str), gt["depth"]
    gt_names = gt["obs_names"].astype(str)
    avail = np.isin(gt_names, names)
    rng = np.random.default_rng(SEED)
    s = pd.Series(labels)
    types = [t for t in s.value_counts().index if t in set(s[avail])][:MAX_TYPES]
    idx = []
    for t in types:
        pool = np.flatnonzero((s.values == t) & avail)
        idx.extend(rng.choice(pool, min(max(1, N_CELLS // len(types)), len(pool)), replace=False))
    idx = np.array(sorted(idx))
    cells = gt_names[idx]
    lab, dep = labels[idx], np.log10(np.maximum(depth[idx], 1))
    pos = {n: i for i, n in enumerate(names)}
    rows = [pos[n] for n in cells]
    panels = [(lbl, m[rows]) for (lbl, _), m in zip(CALS, mats)]
    print(f"[cells] {len(cells)} cells from {len(types)} types | {logits.shape[1]} peaks")

    pal = dict(zip(types, sns.color_palette("tab20" if len(types) > 10 else "tab10", len(types))))
    dmin, dmax = dep.min(), dep.max()
    type_rgb = np.array([pal[t] for t in lab])
    depth_rgb = plt.get_cmap(DEPTH_CMAP)((dep - dmin) / (dmax - dmin + 1e-9))[:, :3]

    # layout in inches, at final size
    left, W_DEN, W_STRIP, GAP, PANEL_GAP = 0.20, 0.16, 0.08, 0.03, 0.10
    BAR_LGAP, W_BAR, right = 0.48, 0.75, 0.14
    n = len(panels)
    W_PANEL = (W - left - (n - 1) * PANEL_GAP - BAR_LGAP - W_BAR - right) / n
    W_HM = W_PANEL - W_DEN - 2 * W_STRIP - GAP
    H_KEY, H_XLAB, H_HM, H_DEN, H_TOP = 0.42, 0.30, 1.55, 0.14, 0.20
    H = H_KEY + H_XLAB + H_HM + H_DEN + H_TOP
    bottom = H_KEY + H_XLAB
    fig = plt.figure(figsize=(W, H))
    axes_in = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    line = dict(color="#333333", linewidth=0.3)

    for i, (name, v) in enumerate(panels):
        v = v.astype(np.float64)
        v = (v - v.min()) / (v.max() - v.min() + 1e-12)
        r_link, c_link = linkage(v, "average", "euclidean"), linkage(v.T, "average", "euclidean")
        r_order = dendrogram(r_link, no_plot=True)["leaves"]
        c_order = dendrogram(c_link, no_plot=True)["leaves"]
        x0 = left + i * (W_PANEL + PANEL_GAP)
        x_hm = x0 + W_DEN + 2 * W_STRIP + GAP

        ax = axes_in(x0, bottom, W_DEN, H_HM)
        dendrogram(r_link, ax=ax, orientation="left", no_labels=True, link_color_func=lambda _: line["color"])
        ax.set_ylim(10 * len(r_order), 0)
        for col in ax.collections:
            col.set_linewidth(line["linewidth"])
        ax.axis("off")

        ax = axes_in(x_hm, bottom + H_HM, W_HM, H_DEN)
        dendrogram(c_link, ax=ax, orientation="top", no_labels=True, link_color_func=lambda _: line["color"])
        for col in ax.collections:
            col.set_linewidth(line["linewidth"] * 0.6)
        ax.axis("off")

        for j, (rgb, tag) in enumerate([(type_rgb, "Type"), (depth_rgb, "Depth")]):
            ax = axes_in(x0 + W_DEN + j * W_STRIP, bottom, W_STRIP, H_HM)
            ax.imshow(rgb[r_order][:, None, :], aspect="auto", interpolation="nearest")
            ax.set_xticks([0], [tag] if i == 0 else [""], rotation=90)
            ax.tick_params(length=0, pad=2)
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

        ax = axes_in(x_hm, bottom, W_HM, H_HM)
        ax.imshow(v[np.ix_(r_order, c_order)], aspect="auto", interpolation="nearest", rasterized=True,
                  cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Variable peaks", labelpad=3)
        ax.set_title(name, pad=H_DEN * 72 + 3)
        if i == 0:
            fig.text((x0 - 0.04) / W, (bottom + H_HM / 2) / H, "Cells", rotation=90, ha="right", va="center")

    # last panel: what the heatmaps cannot show
    xb = W - right - W_BAR
    ax = axes_in(xb, bottom, W_BAR, H_HM)
    ax.bar(np.arange(3), rs, 0.6, color=[col for _, col in CALS])
    ax.axhline(0, color="#444444", lw=0.6)
    for i, r in enumerate(rs):
        ax.annotate(f"{r:+.2f}".replace("-", "\u2212"), (i, r), xytext=(0, 2 if r > 0 else -9), textcoords="offset points", ha="center")
    ax.set_xticks(np.arange(3), ["per-cCRE", "full", "global"], rotation=30, ha="right")
    ax.tick_params(axis="x", pad=1)
    ax.set_ylim(-0.4, 1.0)
    ax.set_xlim(-0.75, 2.5)
    ax.set_ylabel("$r$ with log depth", labelpad=2)
    ax.set_title("Depth written back", pad=H_DEN * 72 + 3)
    ax.spines[["top", "right"]].set_visible(False)

    # key, one row along the bottom
    y_key = 0.08
    BAR_W, BAR_H = 0.75, 0.06

    def scale(x, cmap, vmin, vmax, label, ticks, ticklabels=None):
        cax = axes_in(x, y_key + 0.12, BAR_W, BAR_H)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), cax=cax,
                          orientation="horizontal", ticks=ticks)
        if ticklabels is not None:
            cb.set_ticklabels(ticklabels)
        cb.ax.tick_params(length=2, width=0.5, pad=1)
        cb.outline.set_linewidth(0.5)
        cb.ax.set_title(label, loc="left", pad=2)

    scale(left, "Blues", 0, 1, "Accessibility (scaled)", [0, 1])
    scale(left + 1.20, DEPTH_CMAP, dmin, dmax, "Depth (open cCREs)", [dmin, dmax],
          [f"{10 ** dmin:,.0f}", f"{10 ** dmax:,.0f}"])
    fig.legend(handles=[Patch(color=c, label=t) for t, c in pal.items()], loc="lower left",
               bbox_to_anchor=((left + 2.45) / W, y_key / H), title="Cell type", ncol=5,
               alignment="left", handlelength=0.9, handleheight=0.9, columnspacing=0.8, borderpad=0,
               frameon=False)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "figA3_calibration.pdf"
    for suf in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suf), dpi=300)
    print(f"[save] {out} ({W:.2f} x {H:.2f} in, saved at final size)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ground-truth", required=True, help="Buenrostro2018 ground_truth.npz (select_variable_peaks.py)")
    ap.add_argument("--unicell", required=True, help="unicell_denoised.npz, global calibration (denoise_unicell.py)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    figure_a3(a.ground_truth, a.unicell, a.out_dir)


if __name__ == "__main__":
    main()
