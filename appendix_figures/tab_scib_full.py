"""Appendix table: all nine scIB metrics and the three aggregates behind the report's Fig. 1a-c, as LaTeX.

Input: zero_shot_combined.csv, written by benchmark/reproduce/scbasset/plot_bars.py (long format: model, model_label,
dataset, metric, value). It holds every method: PCA, PeakVI, EpiAgent and UniCell from the lab's runs
(baseline_numbers/), scBasset and EpiFoundation from zero_shot_evaluation.py. Writes the table to --out and prints it.

    python appendix_figures/tab_scib_full.py --scib <bars dir>/zero_shot_combined.csv --out <dir>/tab_scib_full.tex
"""
import argparse
import csv
from pathlib import Path

ROWS = [("pca", "PCA*"), ("peakvi", "PeakVI*"), ("scbasset", "scBasset*"), ("epiagent", "EpiAgent"),
        ("epifoundation", "EpiFoundation"), ("unicell", "UniCell")]
COLS = [("bio_conservation", "Bio"), ("batch_correction", "Batch"), ("total", "Total"),
        ("isolated_labels", "Isol."), ("leiden_nmi", "NMI"), ("leiden_ari", "ARI"), ("silhouette_label", "ASW"),
        ("clisi", "cLISI"), ("bras", "BRAS"), ("ilisi", "iLISI"), ("kbet", "kBET"), ("graph_connectivity", "Conn.")]
DATASETS = [("hdma", r"\textit{HDMA} (L2, scored within each organ and averaged)"), ("mbdrc", r"\textit{mBDRC}")]


def table(scib_csv, out):
    v = {(r["model"], r["dataset"], r["metric"]): float(r["value"]) for r in csv.DictReader(open(scib_csv))}
    L = [r"\begin{table*}[h]", r"\centering\footnotesize",
         r"\caption{All scIB metrics behind \cref{fig:embed}a--c. Bio and Batch are the",
         r"unweighted means of their groups and Total is $0.6$ Bio $+\ 0.4$ Batch;",
         r"isolated labels is $0.500$ throughout on mBDRC, which has no label confined to",
         r"few batches. \textbf{*} marks models fitted on the evaluated dataset.}",
         r"\label{tab:scib_full}",
         r"\begin{tabular}{l" + "r" * len(COLS) + "}", r"\hline",
         " & " + " & ".join(lbl for _, lbl in COLS) + r" \\", r"\hline"]
    for d, title in DATASETS:
        L.append(rf"\multicolumn{{{len(COLS) + 1}}}{{l}}{{{title}}} \\")
        for m, lbl in ROWS:
            L.append(f"{lbl:<15}& " + " & ".join(f"{v[(m, d, c)]:.3f}" for c, _ in COLS) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular}", r"\end{table*}"]
    tex = "\n".join(L) + "\n"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tex)
    print(tex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scib", required=True, help="zero_shot_combined.csv from plot_bars.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    table(a.scib, a.out)


if __name__ == "__main__":
    main()
