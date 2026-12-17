#!/usr/bin/env bash
# Tier-1 smoke test: every pipeline step on tiny dummy data, CPU only (about 10 minutes).
# Shows that the code runs end to end (imports, configs, file formats, output folders), NOT the report's numbers.
#
#   bash smoke_test.sh                 # all steps
#   PYTHON=/path/to/python bash smoke_test.sh
#   SMOKE_OUT=/tmp/smoke bash smoke_test.sh
#
# Each step prints OK / FAIL / SKIP and logs to $SMOKE_OUT/logs/<step>.log. A failed step does not stop the run
# (later steps that need its outputs fail too); the exit code is non-zero if any step failed.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export DUMMY_ROOT="${DUMMY_ROOT:-$REPO/dummy_data}"
export SMOKE_OUT="${SMOKE_OUT:-$REPO/smoke_out}"
export GENOME_DIR="$DUMMY_ROOT/genomes"
export CUDA_VISIBLE_DEVICES=""                       # CPU only, also on a GPU machine
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export MPLBACKEND=Agg PYTHONWARNINGS=ignore

D=$DUMMY_ROOT/datasets; O=$SMOKE_OUT; S=$REPO/benchmark/reproduce/scbasset; F=$S/fig4; P=$REPO/benchmark/reproduce/peakvi
mkdir -p "$O/logs"
cd "$REPO"
declare -a RESULTS=()
FAILED=0

step() {   # step <name> <command...>
    local name=$1; shift
    local log="$O/logs/$name.log" t0=$SECONDS
    printf '%-28s ' "$name"
    if "$@" >"$log" 2>&1; then
        echo "OK    ($((SECONDS - t0)) s)"; RESULTS+=("OK    $name")
    else
        echo "FAIL  ($((SECONDS - t0)) s)  -> $log"; RESULTS+=("FAIL  $name"); FAILED=1
        tail -5 "$log" | sed 's/^/      | /'
    fi
}
skip() { printf '%-28s SKIP  (%s)\n' "$1" "$2"; RESULTS+=("SKIP  $1"); }

echo "repo $REPO | python $($PY -c 'import sys; print(sys.executable)') | out $O"

# ---- data ---------------------------------------------------------------------------------------------------------
step make_dummy_data           $PY dummy/make_dummy_data.py --out "$DUMMY_ROOT"

# ---- scBasset: train, zero-shot scIB, SFT linear probe --------------------------------------------------------------
step scbasset_train            $PY $S/zero_shot_extraction.py --config configs/dummy/scbasset.yaml
step scbasset_zero_shot_scib   $PY $S/zero_shot_evaluation.py --config configs/dummy/scbasset.yaml
step scbasset_sft              $PY $S/supervised_fine_tune_cell_type.py --config configs/dummy/scbasset_sft.yaml

# ---- PeakVI: zero-shot scIB ------------------------------------------------------------------------------------------
step peakvi_zero_shot_scib     $PY $P/zero_shot_integration.py --config configs/dummy/peakvi_zero_shot.yaml

# ---- Fig. 4a: variable peaks, denoising (scBasset, kNN, UniCell stand-in), heatmaps, cluster quality --------------
A=$O/fig4/a
step fig4a_select_peaks_buen   $PY $F/select_variable_peaks.py --input $D/buenrostro.h5ad --var-reference $D/mbdrc.h5ad \
                                   --scbasset-dir $O/scbasset/buenrostro2018 --label-key cell_type --n-peaks 300 \
                                   --n-clusters 5 --n-comps 10 --out $A/buenrostro
step fig4a_select_peaks_hdma   $PY $F/select_variable_peaks.py --input $D/hdma.h5ad \
                                   --scbasset-dir $O/scbasset/hdma --label-key cell_type_L2 --n-peaks 300 \
                                   --n-clusters 10 --n-comps 10 --out $A/hdma
step fig4a_denoise_scbasset_buen $PY $F/denoise_scbasset.py --input $D/buenrostro.h5ad --scbasset-dir $O/scbasset/buenrostro2018 \
                                   --peaks-from $A/buenrostro/ground_truth.npz --batch-key "Batch (HSC)" --no-install-genome \
                                   --out $A/buenrostro/scbasset_denoised.npz
step fig4a_denoise_scbasset_hdma $PY $F/denoise_scbasset.py --input $D/hdma.h5ad --scbasset-dir $O/scbasset/hdma \
                                   --peaks-from $A/hdma/ground_truth.npz --batch-key "Batch (HSC)" --no-install-genome \
                                   --out $A/hdma/scbasset_denoised.npz
step fig4a_denoise_knn_buen    $PY $F/denoise_knn.py --input $D/buenrostro.h5ad --var-reference $D/mbdrc.h5ad \
                                   --regions $O/scbasset/buenrostro2018/regions.npy --ground-truth $A/buenrostro/ground_truth.npz \
                                   --ks 10 50 200 --out-dir $A/buenrostro
step fig4a_denoise_knn_hdma    $PY $F/denoise_knn.py --input $D/hdma.h5ad --regions $O/scbasset/hdma/regions.npy \
                                   --ground-truth $A/hdma/ground_truth.npz --ks 10 50 200 --out-dir $A/hdma
step fig4a_unicell_standin     bash -c "for ds in buenrostro hdma; do $PY dummy/make_dummy_data.py fake-denoised \
                                   --cells $A/\$ds/ground_truth.npz --peaks $A/\$ds/ground_truth.npz \
                                   --out $A/\$ds/unicell_denoised.npz || exit 1; done"
for ds in buenrostro hdma; do
    step fig4a_heatmap_$ds     $PY $F/plot_fig4a.py --ground-truth $A/$ds/ground_truth.npz --zscore \
                                   --denoised scBasset=$A/$ds/scbasset_denoised.npz kNN-200=$A/$ds/knn_k200.npz \
                                   "UniCell MAE"=$A/$ds/unicell_denoised.npz --out $A/$ds/fig4a.pdf
    step fig4a_cluster_quality_$ds $PY $F/cluster_quality.py --ground-truth $A/$ds/ground_truth.npz --n-seeds 3 \
                                   --denoised scBasset=$A/$ds/scbasset_denoised.npz kNN-10=$A/$ds/knn_k10.npz \
                                   kNN-50=$A/$ds/knn_k50.npz kNN-200=$A/$ds/knn_k200.npz \
                                   "UniCell MAE"=$A/$ds/unicell_denoised.npz --out-dir $A/$ds
done
step fig4a_dendrogram_purity   $PY $F/plot_dendrogram_purity.py --summary Buenrostro2018=$A/buenrostro/cluster_quality_summary.csv \
                                   HDMA=$A/hdma/cluster_quality_summary.csv --model-order Raw scBasset kNN-200 "UniCell MAE" \
                                   --out $A/dendrogram_purity.pdf

# ---- Fig. 4b: promoter cCREs + RNA, scVI RNA, denoising, scatter plots ------------------------------------------------
B=$O/fig4/b/pbmc10k; C=$O/fig4/c/pbmc10k
step fig4b_prepare             $PY $F/prepare_fig4b.py --atac $D/pbmc10k_atac.h5ad \
                                   --rna-h5 $D/pbmc10k_rna_filtered_feature_bc_matrix.h5 \
                                   --gtf $DUMMY_ROOT/genomes/annotation/gencode.v32.annotation.gtf.gz \
                                   --scbasset-dir $O/scbasset/pbmc10k --label-key cell_type --out $B
step fig4b_rna_scvi            $PY $F/denoise_rna_scvi.py --data-dir $B --max-epochs 3 --n-samples 2
step fig4b_denoise_scbasset    $PY $F/denoise_scbasset.py --input $D/pbmc10k_atac.h5ad --scbasset-dir $O/scbasset/pbmc10k \
                                   --peaks-from $B/ground_truth.npz --no-install-genome --out $B/scbasset_denoised.npz
step peakvi_train_denoise      $PY $P/train.py --config configs/dummy/peakvi_train.yaml
step fig4bc_denoise_knn        $PY $F/denoise_knn.py --input $D/pbmc10k_atac.h5ad --regions $O/scbasset/pbmc10k/regions.npy \
                                   --ground-truth $B/ground_truth.npz --ks 10 50 200 --smooth ground-truth regions --out-dir $C
step fig4bc_unicell_standin    bash -c "$PY dummy/make_dummy_data.py fake-denoised --cells $B/ground_truth.npz \
                                   --peaks $B/ground_truth.npz --out $B/unicell_denoised.npz && \
                                   $PY dummy/make_dummy_data.py fake-denoised --cells $B/ground_truth.npz \
                                   --peaks $O/scbasset/pbmc10k/regions.npy --out $C/unicell_denoised_all.npz"
for ref in raw scvi; do
    extra=(); [ $ref = scvi ] && extra=(--rna $B/rna_scvi.npz)
    step fig4b_plot_$ref       $PY $F/plot_fig4b.py --data-dir $B --denoised scBasset=$B/scbasset_denoised.npz \
                                   kNN-50=$C/knn_k50.npz kNN-200=$C/knn_k200.npz "UniCell MAE"=$B/unicell_denoised.npz \
                                   "${extra[@]}" --out $B/fig4b_$ref.pdf
done

# ---- Fig. 4c: all-region denoising, metrics with bootstrap CIs, plot ----------------------------------------------------
step fig4c_denoise_scbasset_all $PY $F/denoise_scbasset.py --input $D/pbmc10k_atac.h5ad --scbasset-dir $O/scbasset/pbmc10k \
                                   --regions $O/scbasset/pbmc10k/regions.npy --no-install-genome \
                                   --out $C/scbasset_denoised_all.npz
step fig4c_metrics             $PY $F/prepare_fig4c.py --data-dir $B --scbasset-dir $O/scbasset/pbmc10k \
                                   --atac $D/pbmc10k_atac.h5ad --rna-labels $D/pbmc10k_rna_annotated.h5ad \
                                   --all-regions scBasset=$C/scbasset_denoised_all.npz PeakVI=$O/peakvi/srs/pbmc10k/peakvi_denoised_all.npz \
                                   UniCell=$C/unicell_denoised_all.npz kNN-10=$C/knn_k10_all.npz kNN-50=$C/knn_k50_all.npz \
                                   kNN-200=$C/knn_k200_all.npz \
                                   --promoters scBasset=$B/scbasset_denoised.npz PeakVI=$O/peakvi/srs/pbmc10k/peakvi_denoised.npz \
                                   UniCell=$B/unicell_denoised.npz kNN-10=$C/knn_k10.npz kNN-50=$C/knn_k50.npz \
                                   kNN-200=$C/knn_k200.npz \
                                   --knn-graph $C/knn_graph.npz --bootstrap 50 --out $C/fig4c_metrics.csv
step fig4c_plot                $PY $F/plot_fig4c.py --metrics $C/fig4c_metrics.csv --out $C/fig4c.pdf

# ---- benchmark bar plots (shipped baseline numbers + this run's scBasset rows) ------------------------------------
step bar_plots                 $PY $S/plot_bars.py --out-dir $O/bars \
                                   --scbasset-zero-shot $O/scbasset/zero_shot/plot_metrics.csv \
                                   --scbasset-sft $O/scbasset/sft/plot_metrics.csv

# ---- appendix figures and tables (appendix_figures/) --------------------------------------------------------------------
X=$O/appendix
step appendix_figA1            $PY appendix_figures/figA1_cluster_quality.py --buenrostro $A/buenrostro/cluster_quality_summary.csv \
                                   --hdma $A/hdma/cluster_quality_summary.csv --out-dir $X
step appendix_figA3            $PY appendix_figures/figA3_calibration.py --ground-truth $A/buenrostro/ground_truth.npz \
                                   --unicell $A/buenrostro/unicell_denoised.npz --out-dir $X
step appendix_tab_asw          $PY appendix_figures/tab_asw_per_type.py --asw-per-type $C/fig4c_metrics_asw_per_type.csv \
                                   --metrics $C/fig4c_metrics.csv --out $X/tab_asw_per_type.tex
step appendix_tab_scib         $PY appendix_figures/tab_scib_full.py --scib $O/bars/zero_shot_combined.csv \
                                   --out $X/tab_scib_full.tex

# ---- EpiFoundation: needs an NVIDIA A100-class GPU, flash-attn and the public HF checkpoint ---------------------------
skip epifoundation_extract "needs a GPU with flash-attn; see README, EpiFoundation"

echo; echo "== summary"; printf '%s\n' "${RESULTS[@]}"
n_ok=$(printf '%s\n' "${RESULTS[@]}" | grep -c '^OK'); n_fail=$(printf '%s\n' "${RESULTS[@]}" | grep -c '^FAIL')
echo "$n_ok OK, $n_fail FAIL | outputs in $O, logs in $O/logs"
exit $FAILED
