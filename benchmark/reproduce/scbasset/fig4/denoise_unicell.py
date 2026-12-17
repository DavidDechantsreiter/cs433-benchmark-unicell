"""Fig. 4: UniCell MAE denoised accessibility for a fixed set of query cCREs.

All query cCREs are held out of each cell's encoder input. The MAE query head
scores every query from the remaining accessible cCREs and the cell's CLS state.

Training samples positive/negative queries with cCRE-frequency-dependent probabilities, so raw
logits are calibrated to that sampling, not to P(open). As in zero_shot_imputation.score_cells_bayes:
    p = sigmoid(z - log(pi_pos / pi_neg) - log(Z_neg / Z_pos))
  --calibration global : per-cCRE offset + ONE shared constant (median of the per-cell constants over
                         the scored cells). Calibrated overall level, but no cell-to-cell depth term,
                         like scBasset without its cell bias (default)
  --calibration full   : both terms per cell (Hang's zero-shot imputation); the per-cell constant
                         tracks depth (row mean vs log depth r ~ +0.7 on Buenrostro)
  --calibration ccre   : only the per-cCRE offset (overall level stays too high)
  --calibration none   : raw sigmoid(z) (old behaviour)
Output: .npz with X (cells x peaks, float32 in [0, 1]), logits (raw, uncorrected), ccre_offset,
cell_constant, obs_names, var_names, calibration.

    python benchmark/reproduce/scbasset/fig4/denoise_unicell.py \
        --checkpoint /mlbio_scratch/guohang/pretrained/unicell_mae_scaling_frag1000_tss4_frip0.2_friv0.4_ns4/unicell_mae_step00400000.pt \
        --input /mlbio_scratch/guohang/dataset/HDMA/processed/inhouse_encode4/HDMA-cell_by_cCRE.h5ad \
        --ground-truth /mlbio_scratch/dechants/outputs/fig4/hdma_var_L2/ground_truth.npz \
        --out /mlbio_scratch/dechants/outputs/fig4/hdma_var_L2/unicell_denoised.npz \
        --calibration global \
        --ccre-frequency-path /mlbio_scratch/guohang/dataset/epiagent/pretrain_corpus_encode4/frag1000_tss4_frip0.2_friv0.4_ns4/meta/ccre_document_frequency.npy

--regions <file.npy> replaces the ground truth's var_names as the query cCREs (cells and labels still come from
--ground-truth), e.g. scBasset's regions.npy for all training regions (Fig. 4c left). --batch-size sets the
number of cells per forward pass (default 8); lower it if many queries run out of GPU memory.
"""
import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.nn.utils.rnn import pad_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.reproduce.scbasset.zero_shot_extraction import (  # noqa: E402
    attach_reference_coordinates,
)
from benchmark.unicell_mae_atac.evaluation_utils import (  # noqa: E402
    collate_cell_records,
    load_checkpoint,
    load_mae_model,
)
from models.unicell_mae_atac.collator import build_query_sampling_probabilities  # noqa: E402
from models.unicell_mae_atac.objective import build_mae_atac_logits  # noqa: E402

MAX_ACCESSIBLE_TOKENS = 8190
INFERENCE_BATCH_SIZE = 8
NUM_SPECIAL_TOKENS = 4


def _selected_cell_indices(obs_names, labels, cells_per_type):
    if cells_per_type <= 0:
        raise ValueError("--cells-per-type must be a positive integer")
    if len(obs_names) != len(labels):
        raise ValueError("ground-truth obs_names and labels have different lengths")
    if not pd.Index(obs_names).is_unique:
        raise ValueError("ground-truth obs_names must be unique")

    rng = np.random.default_rng(0)
    selected = []
    for label in pd.unique(labels):
        group_indices = np.flatnonzero(labels == label)
        if group_indices.size > cells_per_type:
            group_indices = rng.choice(
                group_indices,
                size=cells_per_type,
                replace=False,
            )
        selected.extend(group_indices.tolist())
    return np.sort(np.asarray(selected, dtype=np.int64))


def _open_columns(matrix, row_index):
    row = matrix[int(row_index)]
    if sparse.issparse(row):
        row = row.tocsr()
        columns = row.indices[row.data != 0]
    else:
        columns = np.flatnonzero(np.asarray(row).reshape(-1))
    return np.unique(np.asarray(columns, dtype=np.int64))


def _load_model(checkpoint_path, device):
    checkpoint = load_checkpoint(checkpoint_path)
    model_config = checkpoint["config"]["model"]
    data_config = dict(checkpoint["config"]["data"])
    borzoi_path = model_config.get("borzoi_embedding_path")

    if not borzoi_path or not Path(borzoi_path).expanduser().is_file():
        from omegaconf import OmegaConf

        # configs/ lives next to the UniCell checkout that provides the `models` package (on PYTHONPATH),
        # which is not this repository; fall back to this repository's root for the in-repo layout
        import models
        candidates = [Path(models.__file__).resolve().parents[1] / "configs" / "unicell_mae_atac.yaml",
                      PROJECT_ROOT / "configs" / "unicell_mae_atac.yaml"]
        fallback_config_path = next((c for c in candidates if c.is_file()), candidates[0])
        fallback_config = OmegaConf.load(fallback_config_path)
        fallback_path = fallback_config.model.get("borzoi_embedding_path")
        if not fallback_path:
            raise ValueError(
                f"no Borzoi embedding path in {checkpoint_path} or "
                f"{fallback_config_path}"
            )
        if not Path(fallback_path).expanduser().is_file():
            raise FileNotFoundError(
                f"Borzoi embedding table not found at checkpoint path "
                f"{borzoi_path!r} or fallback path {fallback_path!r}"
            )

        model_config["borzoi_embedding_path"] = str(fallback_path)
        print(
            f"[model] using Borzoi embedding table from config: {fallback_path}",
            flush=True,
        )
        from models.unicell_mae_atac.processing_unicell_mae import (
            UniCellMAEATACModel,
        )

        model = UniCellMAEATACModel(OmegaConf.create(model_config), device)
        model.encoder.load_state_dict(checkpoint["model"], strict=True)
        checkpoint_heads = checkpoint.get("heads")
        if checkpoint_heads is None:
            raise KeyError("checkpoint has no MAE objective heads")
        current_heads = model.heads.state_dict()
        compatible_heads = {
            name: value
            for name, value in checkpoint_heads.items()
            if name in current_heads and current_heads[name].shape == value.shape
        }
        missing_heads = set(current_heads) - set(compatible_heads)
        if missing_heads:
            raise ValueError(
                "checkpoint is missing compatible MAE head parameters: "
                f"{sorted(missing_heads)}"
            )
        model.heads.load_state_dict(compatible_heads, strict=True)
        encoder, heads = model.encoder, model.heads
        model_config = OmegaConf.create(model_config)
        del checkpoint
    else:
        print(f"[model] using Borzoi embedding table: {borzoi_path}", flush=True)
        del checkpoint
        encoder, heads, model_config, checkpoint, device = load_mae_model(
            checkpoint_path,
            device=device,
        )
        del checkpoint

    encoder.eval()
    heads.eval()
    return encoder, heads, model_config, data_config, device


def _sampling_priors(data_config, num_ccres, frequency_override):
    frequency_path = frequency_override or data_config["ccre_frequency_path"]
    if not Path(frequency_path).expanduser().is_file():
        raise FileNotFoundError(
            f"cCRE frequency table not found at {frequency_path!r}; pass --ccre-frequency-path"
        )
    print(f"[calibration] sampling prior from {frequency_path}", flush=True)
    return build_query_sampling_probabilities(
        frequency_path,
        num_ccres,
        uniform_mixture=float(data_config["query_sampling_uniform_mixture"]),
        target_power=float(data_config["query_target_power"]),
        smoothing=float(data_config["query_sampling_smoothing"]),
    )


def write_meta(out, args=None, **fields):
    """<out stem>.meta.json next to an output: command line, arguments, run settings, git commit, time."""
    import json
    import subprocess
    import time

    def git(*cmd):      # None where git is not installed (e.g. the Docker image), so the output is still written
        try:
            return subprocess.run(["git", *cmd], cwd=Path(__file__).resolve().parent, capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            return None

    status = git("status", "--porcelain")

    meta = {"argv": sys.argv, "args": vars(args) if args is not None else None, **fields,
            "git_commit": git("rev-parse", "HEAD"), "git_uncommitted_changes": None if status is None else bool(status),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = Path(out).with_suffix(".meta.json")
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"[meta] {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "/mlbio_scratch/guohang/pretrained/"
            "unicell_mae_scaling_frag1000_tss4_frip0.2_friv0.4_ns4/"
            "unicell_mae_step00400000.pt"
        ),
    )
    parser.add_argument("--input", required=True, help="cell x cCRE h5ad")
    parser.add_argument(
        "--ground-truth",
        required=True,
        help="ground_truth.npz containing var_names, obs_names and labels",
    )
    parser.add_argument(
        "--var-reference",
        help="optional h5ad used to restore coordinate cCRE var_names",
    )
    parser.add_argument("--cells-per-type", type=int, default=300)
    parser.add_argument("--calibration", choices=("global", "full", "ccre", "none"), default="global",
                        help="undo the training query-sampling bias (see module docstring)")
    parser.add_argument("--ccre-frequency-path",
                        help="override the checkpoint's ccre_frequency_path (if it points to another cluster)")
    parser.add_argument("--out", required=True, help="output .npz")
    parser.add_argument("--full-input", action="store_true")
    parser.add_argument("--regions", help="optional .npy of query cCRE names; overrides the ground truth's var_names")
    parser.add_argument("--batch-size", type=int, default=INFERENCE_BATCH_SIZE, help="cells per forward pass")
    args = parser.parse_args()

    with np.load(args.ground_truth, allow_pickle=False) as ground_truth:
        required = ("var_names", "obs_names", "labels")
        missing = [key for key in required if key not in ground_truth]
        if missing:
            raise ValueError(f"ground-truth file is missing arrays: {missing}")
        query_names = ground_truth["var_names"].astype(str)
        ground_truth_cells = ground_truth["obs_names"].astype(str)
        labels = ground_truth["labels"].astype(str)
    if args.regions:
        query_names = np.load(args.regions).astype(str)

    if query_names.size == 0:
        raise ValueError("ground-truth var_names contains no query cCREs")
    if not pd.Index(query_names).is_unique:
        raise ValueError("ground-truth var_names must be unique")
    selected = _selected_cell_indices(
        ground_truth_cells,
        labels,
        args.cells_per_type,
    )
    if selected.size == 0:
        raise ValueError("ground-truth file contains no cells to score")
    selected_names = ground_truth_cells[selected]
    selected_labels = labels[selected]

    adata = ad.read_h5ad(args.input, backed="r")
    if args.var_reference:
        adata = attach_reference_coordinates(adata, args.var_reference)

    var_names = pd.Index(adata.var_names.astype(str))
    if not var_names.is_unique:
        raise ValueError("--input var_names must be unique")
    query_columns = var_names.get_indexer(query_names)
    if (query_columns < 0).any():
        missing_names = query_names[query_columns < 0]
        raise ValueError(
            f"{missing_names.size} query cCREs are missing from --input, "
            f"for example {missing_names[:3].tolist()}"
        )

    input_rows = pd.Index(adata.obs_names.astype(str)).get_indexer(selected_names)
    if (input_rows < 0).any():
        missing_cells = selected_names[input_rows < 0]
        raise ValueError(
            f"{missing_cells.size} selected ground-truth cells are missing "
            f"from --input, for example {missing_cells[:3].tolist()}"
        )

    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("UniCell MAE inference requires a CUDA device")
    encoder, heads, model_config, data_config, device = _load_model(args.checkpoint, device)
    num_special_tokens = int(
        model_config.get("num_special_tokens", NUM_SPECIAL_TOKENS)
    )
    vocab_size = int(model_config.vocab_size)
    if int(adata.n_vars) != vocab_size - num_special_tokens:
        raise ValueError(
            f"--input has {adata.n_vars} cCREs; checkpoint expects "
            f"{vocab_size - num_special_tokens}"
        )
    if query_columns.max(initial=-1) + num_special_tokens >= vocab_size:
        raise ValueError("query cCRE column maps outside the checkpoint vocabulary")
    query_ids = torch.as_tensor(
        query_columns + num_special_tokens,
        dtype=torch.long,
    )
    positive_p, negative_p = _sampling_priors(data_config, int(adata.n_vars), args.ccre_frequency_path)
    ccre_offset = (np.log(positive_p[query_columns]) - np.log(negative_p[query_columns])).astype(np.float32)
    query_column_mask = np.zeros(adata.n_vars, dtype=bool)
    query_column_mask[query_columns] = True
    print(
        f"[setup] {query_names.size:,} query cCREs x {selected.size:,} cells "
        f"({len(pd.unique(selected_labels))} labels)",
        flush=True,
    )

    predictions = []
    query_open = []          # per cell: which queries are truly open (for the sanity check)
    context_lengths = []
    cell_constants = []      # log(Z_neg / Z_pos) over the cell's visible open cCREs (before the token cap)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, selected.size, args.batch_size):
            batch_rows = input_rows[start : start + args.batch_size]
            cell_sequences = []
            cell_attention_masks = []
            for input_row in batch_rows:
                open_columns = _open_columns(adata.X, input_row)
                query_open.append(np.isin(query_columns, open_columns))
                if args.full_input:
                    context_columns = open_columns
                else:
                    context_columns = open_columns[~query_column_mask[open_columns]]
                context_lengths.append(context_columns.size)
                cell_constants.append(np.log(
                    (1.0 - negative_p[context_columns].sum()) / positive_p[context_columns].sum()
                ))
                token_ids = context_columns + num_special_tokens
                collated = collate_cell_records(
                    [{"token_ids": token_ids}],
                    max_accessible_tokens=MAX_ACCESSIBLE_TOKENS,
                    seed=int(input_row),
                )
                cell_sequences.append(collated["input_ids"][0])
                cell_attention_masks.append(collated["attention_mask"][0])

            input_ids = pad_sequence(
                cell_sequences,
                batch_first=True,
                padding_value=0,
            ).to(device)
            attention_mask = pad_sequence(
                cell_attention_masks,
                batch_first=True,
                padding_value=0,
            ).to(device)

            batch_size = len(batch_rows)
            query_input_ids = query_ids.unsqueeze(0).expand(batch_size, -1).to(device)
            query_attention_mask = torch.ones_like(query_input_ids, dtype=torch.bool)
            micro_batch = {
                "student_attention_mask": attention_mask,   # read by the context head, if the checkpoint has one
                "query_input_ids": query_input_ids,
                "query_attention_mask": query_attention_mask,
                "query_labels": torch.full(
                    query_input_ids.shape,
                    -1.0,
                    dtype=torch.float32,
                    device=device,
                ),
                "cca_pair_ids": [query_ids] * batch_size,
                "cca_pair_mask": query_attention_mask,
            }
            student_batch = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "cca_pair_ids": query_input_ids[query_attention_mask],
            }
            # encoder AND head under the same autocast, so the head gets matching dtypes (as in training)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                student_hidden, query_ccre_emb = encoder(
                    student_batch,
                    compute_ccre=True,
                )
                logits = build_mae_atac_logits(
                    student_hidden,
                    query_ccre_emb,
                    micro_batch,
                    heads,
                )
            predictions.append(logits["mae_logits"].float().cpu().numpy())
            print(
                f"[infer] {min(start + batch_size, selected.size):,}/"
                f"{selected.size:,} cells",
                flush=True,
            )

    raw_logits = np.concatenate(predictions, axis=0).astype(np.float32, copy=False)
    cell_constants = np.asarray(cell_constants, dtype=np.float32)
    corrected = raw_logits.copy()
    if args.calibration != "none":
        corrected -= ccre_offset[None, :]
    if args.calibration == "full":
        corrected -= cell_constants[:, None]
    elif args.calibration == "global":
        corrected -= float(np.median(cell_constants))
    output = (1.0 / (1.0 + np.exp(-corrected))).astype(np.float32)
    print(f"[calibration] {args.calibration} | mean P raw {(1 / (1 + np.exp(-raw_logits))).mean():.3f} "
          f"-> corrected {output.mean():.3f}", flush=True)
    elapsed = time.time() - t0
    query_open = np.vstack(query_open)
    context_lengths = np.asarray(context_lengths)
    print(f"[context] median {int(np.median(context_lengths)):,} cCREs after hold-out | "
          f"{(context_lengths > MAX_ACCESSIBLE_TOKENS).sum():,} cells subsampled to {MAX_ACCESSIBLE_TOKENS:,}",
          flush=True)
    print(f"[speed] {selected.size / elapsed:.1f} cells/s", flush=True)
    # SANITY: held-out queries that are truly open should get clearly higher P(open) than closed ones
    p_open, p_closed = output[query_open].mean(), output[~query_open].mean()
    print(f"[sanity] mean P(open): truly open queries {p_open:.3f} vs truly closed {p_closed:.3f} "
          f"({query_open.mean():.1%} of entries open)", flush=True)
    if p_open <= p_closed:
        print("[sanity] WARNING: open queries are not scored higher than closed ones; "
              "check the name -> column -> vocab ID mapping before using these predictions", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        X=output,
        logits=raw_logits,
        ccre_offset=ccre_offset,
        cell_constant=cell_constants,
        calibration=np.asarray(args.calibration),
        obs_names=selected_names,
        var_names=query_names,
    )
    write_meta(out_path, args,
               calibration=args.calibration, full_input=bool(args.full_input),
               global_constant=float(np.median(cell_constants)) if args.calibration == "global" else None,
               n_cells=int(selected.size), n_regions=int(query_names.size), batch_size=args.batch_size,
               seed="token-cap subsampling seeded by each cell's input row index (deterministic)",
               region_source=args.regions or args.ground_truth)
    print(
        f"[save] {output.shape} | value range "
        f"{output.min():.3f}–{output.max():.3f}, mean {output.mean():.3f} "
        f"-> {out_path}",
        flush=True,
    )
    if hasattr(adata, "file"):
        adata.file.close()


if __name__ == "__main__":
    main()


# add epifondation (add denoising script and add to the comparison)
# qualitative metrics for the hierarchical clustering (visually looks good, but need to quantify)
# Add figure b
# two clusters for each modality
#  Raw, peakvi, ours, scbasset for figure
# see about epiagent