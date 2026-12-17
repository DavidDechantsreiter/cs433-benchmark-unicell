"""Why the global calibration and not the full one: the per-cell constant is a depth measurement.

UniCell's query head gives a logit z_ij per cCRE. Pretraining samples open and closed cCREs in equal
numbers, so the head learns the odds under that sampling; Bayes' rule corrects it with a per-cCRE term
b_j and a per-cell term c_i (see denoise_unicell.py). The three usable calibrations are

    ccre    p = sigmoid(z - b_j)                 per-cCRE offset only
    full    p = sigmoid(z - b_j - c_i)           both terms per cell   (Hang's zero-shot imputation)
    global  p = sigmoid(z - b_j - median_i c_i)  one shared constant   (used for every number we report)

c_i is log(Z_neg / Z_pos) over the cell's open input cCREs, so it is set by HOW MANY cCREs the cell has
open -- that is, by sequencing depth. Subtracting it per cell therefore writes depth back into the
denoised profile. That is invisible in the Fig. 4b/4c agreement with RNA, which correlates each cell
with itself and barely moves under a constant logit shift, but it is fatal for the Fig. 4a clustering,
which compares cells to each other: a depth gradient is exactly what makes RAW profiles cluster into a
staircase (ARI ~ 0).

This script computes that claim instead of asserting it. For each calibration it reports the Pearson
correlation between a cell's mean denoised value and its log10 sequencing depth, plus r(c_i, log depth).

    python benchmark/reproduce/scbasset/fig4/calibration_depth_check.py \
        --denoised /mlbio_scratch/dechants/outputs/fig4/a/global/unicell_denoised.npz \
        --ground-truth /mlbio_scratch/dechants/outputs/fig4/a/buenrostro_var/ground_truth.npz

Any --denoised written by denoise_unicell.py works whatever calibration produced it: the file stores
logits, ccre_offset and cell_constant separately, so all three are recomputed from one run and the
comparison is on identical cells and cCREs by construction. --ground-truth supplies depth, and the
cells are matched by name (the denoised file may hold a subset).

Reported for the paper (Buenrostro2018 / HDMA / PBMC10k), r(mean denoised, log depth):
    ccre     -0.06                 full     +0.74 / +0.84 / +0.75
    global   -0.16 / +0.12 / -0.35  and r(c_i, log depth) = -1.00 / -0.99 / -0.98
"""
import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--denoised", required=True, help="unicell_denoised*.npz from denoise_unicell.py")
    p.add_argument("--ground-truth", required=True, help="ground_truth.npz from select_variable_peaks.py (for depth)")
    args = p.parse_args()

    z = np.load(args.denoised, allow_pickle=False)
    for k in ("logits", "ccre_offset", "cell_constant", "obs_names"):
        if k not in z.files:
            raise SystemExit(f"{args.denoised} has no '{k}': it predates the calibration fields, rerun denoise_unicell.py")
    gt = np.load(args.ground_truth, allow_pickle=False)
    if "depth" not in gt.files:
        raise SystemExit(f"{args.ground_truth} has no 'depth'")

    logits, off, c = z["logits"], z["ccre_offset"], z["cell_constant"]
    depth = dict(zip(gt["obs_names"].tolist(), gt["depth"].tolist()))
    missing = [n for n in z["obs_names"].tolist() if n not in depth]
    if missing:
        raise SystemExit(f"{len(missing)} denoised cells are absent from the ground truth, e.g. {missing[0]}")
    log_depth = np.log10(np.array([depth[n] for n in z["obs_names"].tolist()], dtype=float))

    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))
    cals = [("ccre", sigmoid(logits - off)),
            ("full", sigmoid(logits - off - c[:, None])),
            ("global", sigmoid(logits - off - float(np.median(c))))]

    stored = str(z["calibration"]) if "calibration" in z.files else "not recorded"
    print(f"{args.denoised}")
    print(f"  {logits.shape[0]:,} cells x {logits.shape[1]:,} cCREs | written with calibration '{stored}'")
    print(f"  c_i: median {np.median(c):.3f}, range {c.min():.3f} to {c.max():.3f}")
    print(f"  r(c_i, log10 depth) = {np.corrcoef(c, log_depth)[0, 1]:+.3f}   "
          f"(a per-cell constant that IS depth)\n")
    print(f"  {'calibration':<12}{'mean p':>9}{'frac p>0.5':>12}{'r(mean p, log depth)':>23}")
    for name, m in cals:
        r = np.corrcoef(m.mean(axis=1), log_depth)[0, 1]
        print(f"  {name:<12}{m.mean():>9.3f}{(m > 0.5).mean():>12.3f}{r:>+23.3f}")
    print("\n  'full' tracks depth; 'global' does not, which is why every reported number uses 'global'.")


if __name__ == "__main__":
    main()
