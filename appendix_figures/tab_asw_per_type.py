"""Appendix table: cell-type ASW per PBMC10k cell type (Fig. 4c), as LaTeX.

Inputs, both written by benchmark/reproduce/scbasset/fig4/prepare_fig4c.py (with --knn-graph):
    --asw-per-type  <stem>_asw_per_type.csv   per type: n, every method's mean silhouette, kNN-200 same-type share
    --metrics       <stem>.csv                the cell-averaged and type-averaged ASW rows
Bold = best denoising method per row (Raw excluded). Share: the mean fraction of the 200 cells kNN-200 averages into
a cell that have its type; types below 0.5 are "blurred" (prepare_fig4c.py, BLUR_SHARE) and get a dagger.
Writes the table to --out and prints it.

    python appendix_figures/tab_asw_per_type.py --asw-per-type <dir>/fig4c_metrics_asw_per_type.csv \
        --metrics <dir>/fig4c_metrics.csv --out <dir>/tab_asw_per_type.tex
"""
import argparse
import csv
from pathlib import Path

METHODS = [("raw", "Raw"), ("scBasset", "scBasset*"), ("PeakVI", "PeakVI*"), ("UniCell", "UniCell"),
           ("kNN-10", "kNN-10*"), ("kNN-50", "kNN-50*"), ("kNN-200", "kNN-200*")]


def row(cells, vals, best):
    out = [f"\\textbf{{{v:.3f}}}" if (i > 0 and v == best) else f"{v:.3f}" for i, v in enumerate(vals)]
    return " & ".join(cells + out)


def table(asw_per_type_csv, metrics_csv, out):
    types = list(csv.DictReader(open(asw_per_type_csv)))
    agg = {(r["method"], r["metric"]): float(r["value"]) for r in csv.DictReader(open(metrics_csv))
           if r["metric"] in ("asw", "asw_per_type")}
    L = [r"\begin{table*}[!t]", r"\centering\footnotesize",
         r"\caption{Cell-type ASW per PBMC10k cell type (\cref{fig:denoise}c), types ordered by size. "
         r"Bold is the best denoising method per row. Share: for kNN-200, the mean fraction of the 200 "
         r"cells averaged into a cell that have its type; $\dagger$ marks the types it blurs (share "
         r"below $0.5$). The last two rows average over types (every type counts once) and over cells. "
         r"\textbf{*} marks methods fitted on the evaluated cells.}",
         r"\label{tab:asw_per_type}",
         r"\begin{tabular}{lr" + "r" * len(METHODS) + "r}", r"\hline",
         "Cell type & $n$ & " + " & ".join(lbl for _, lbl in METHODS) + r" & Share \\", r"\hline"]
    for t in types:
        vals = [float(t[f"asw_{m}"]) for m, _ in METHODS]
        name = t["type"].replace("_", r"\_") + (r"$^\dagger$" if t["blurred_k200"] == "True" else "")
        share = f"{float(t['same_type_share_k200']):.2f}"
        L.append(row([name, f"{int(t['n']):,}".replace(",", "{,}")], vals, max(vals[1:])) + f" & {share} " + r"\\")
    L.append(r"\hline")
    for metric, label in (("asw_per_type", "Mean over types"), ("asw", "Cell-averaged")):
        vals = [agg[(m, metric)] for m, _ in METHODS]
        L.append(row([label, ""], vals, max(vals[1:])) + r" & \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(L) + "\n"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tex)
    print(tex)
    blurred = sum(t["blurred_k200"] == "True" for t in types)
    print(f"% {len(types)} types, {blurred} blurred at k=200")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asw-per-type", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    table(a.asw_per_type, a.metrics, a.out)


if __name__ == "__main__":
    main()
