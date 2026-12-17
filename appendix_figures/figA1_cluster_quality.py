"""Appendix Fig. A1: dendrogram purity (a) and ARI (b) of hierarchical clustering on the denoised profiles,
Buenrostro2018 and HDMA (L2), mean +- s.d. over the 20 stratified samples of ~200 cells.

Inputs: cluster_quality_summary.csv of each dataset, written by benchmark/reproduce/scbasset/fig4/cluster_quality.py.
Writes figA1_cluster_quality.{pdf,png} and figA1_numbers_shown.csv (every value drawn) into --out-dir.

    python appendix_figures/figA1_cluster_quality.py \\
        --buenrostro <buenrostro>/cluster_quality_summary.csv --hdma <hdma_L2>/cluster_quality_summary.csv --out-dir <dir>
"""
import argparse

import pandas as pd

import style as M

KEYS = {"Raw": "raw", "scBasset": "scbasset", "kNN-50": "knn50", "kNN-200": "knn200", "UniCell MAE": "unicell"}


def figure_a1(summaries, out_dir):
    datasets = [("buenrostro", "Buenrostro2018"), ("hdma_L2", "HDMA")]
    metrics = [("dendrogram_purity", "Dendrogram purity"), ("ari", "ARI")]
    vals = {m: {d: {} for d, _ in datasets} for m, _ in metrics}
    errs = {m: {d: {} for d, _ in datasets} for m, _ in metrics}
    for d, _ in datasets:
        path = summaries[d]
        df = pd.read_csv(path)
        df = df[df.cells == "sampled"]
        for _, r in df.iterrows():
            if r.method not in KEYS:
                continue
            k = KEYS[r.method]
            for m, _t in metrics:
                mean, sd = r[f"{m}_mean"], r[f"{m}_sd"]
                vals[m][d][k], errs[m][d][k] = mean, (mean - sd, mean + sd)
                M.record("A1", "ab"[[x for x, _ in metrics].index(m)], d, k, m, mean, mean - sd, mean + sd, path)

    plt = M.plt
    H, n = 2.05, len(metrics)                  # full \textwidth, panels side by side
    left, right, bottom, top, gap = 0.42, 0.06, 0.52, 0.22, 0.50
    pw = (M.W - left - right - (n - 1) * gap) / n
    fig = plt.figure(figsize=(M.W, H))
    axes = []
    for i, (m, title) in enumerate(metrics):
        ax = fig.add_axes([(left + i * (pw + gap)) / M.W, bottom / H, pw / M.W, (H - bottom - top) / H])
        M.bars(ax, [d for d, _ in datasets], vals[m], errs=errs[m],
               group_labels=[lbl for _, lbl in datasets], value_labels=False)
        ax.set_ylim(0, 0.8)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(title)
        ax.set_ylabel("Score")
        M.letter(fig, ax, "ab"[i], dx=-0.36, dy=0.04)
        axes.append(ax)
    M.shared_legend(fig, axes, y=0.0, ncol=5)
    M.save(fig, out_dir, "figA1_cluster_quality")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buenrostro", required=True, help="Buenrostro2018 cluster_quality_summary.csv")
    ap.add_argument("--hdma", required=True, help="HDMA (L2) cluster_quality_summary.csv")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    figure_a1({"buenrostro": a.buenrostro, "hdma_L2": a.hdma}, a.out_dir)
    numbers = pd.DataFrame(M.NUMBERS)
    numbers.to_csv(f"{a.out_dir}/figA1_numbers_shown.csv", index=False)
    print(numbers.drop(columns="source").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
