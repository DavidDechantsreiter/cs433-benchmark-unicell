import os
import json, pandas as pd

d = os.path.expandvars("${MODEL_DIR}") + "/epifoundation"
atac = json.load(open(f"{d}/vocab/atac_vocab.json"))

#ignore <pad> <cls> <mask> and <eos>
peaks = [tok for tok, idx in sorted(atac.items(), key=lambda kv: kv[1]) if not tok.startswith("<")]

bed = pd.Series(peaks).str.rsplit("-", n=2, expand=True)
bed.columns = ["chrom", "start", "end"]
bed[["start", "end"]] = bed[["start", "end"]].astype(int)
bed["name"] = peaks                                   # original token, needed for the vocab lookup later

print(len(bed), "peaks")                              # 524151
print(bed["chrom"].value_counts().head(30))           # which chromosomes / contigs
print((bed["end"] - bed["start"]).describe())         # peak widths

bed.sort_values(["chrom", "start"]).to_csv(
    os.path.expandvars("${EVAL_DATA_ROOT}") + "/epifoundation/epifoundation_peaks.bed", sep="\t", header=False, index=False)