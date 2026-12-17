import argparse
import json
import logging
import os
import re
import sys
import time
import anndata as ad

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

# ------------ Config and logging ------------
log = logging.getLogger("epifoundation")

SPECIALS = ["<pad>", "<mask>", "<cls>", "<eos>"]
PAD, CLS = "<pad>", "<cls>"

MODEL_CFG = dict(
    embed_dim=512, depth=6, heads=8, head_dim=1024,  # head_dim is passed as FFN d_hid
    dropout=0.15, cell_emb_style="cls", mvc_arch_style="concat query",
    use_batch_labels=False, use_chr_labels=True, encoder="transformer",
    transformer_backend="flash",
)

ATAC_MAX_LEN = 12000

CONTIGS_10X_2020A = [
    "GL000009.2", "GL000194.1", "GL000195.1", "GL000205.2", "GL000213.1", "GL000218.1",
    "GL000219.1", "KI270711.1", "KI270713.1", "KI270721.1", "KI270726.1", "KI270727.1",
    "KI270728.1", "KI270731.1", "KI270734.1",
]
STD_CHROMS = ["chr%d" % i for i in range(1, 23)] + ["chrX", "chrY", "chrM"]

# ------------ Vocab and checkpoint loading ------------
def build_vocab(tokens):
    """Reproduces GeneVocab(tokens, specials=SPECIALS, special_first=True): every token has
    count 1, so the order is specials + alphabetical (Python string sort)."""
    toks = SPECIALS + sorted(set(tokens))
    return {t: i for i, t in enumerate(toks)}


def read_peak_bed(path):
    bed = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 3],
                      names=["chrom", "start", "end", "name"])
    bed["start"] = bed["start"].astype(np.int64)
    bed["end"] = bed["end"].astype(np.int64)
    return bed

def load_atac_vocab(cfg):
    if cfg.get("atac_vocab"):
        with open(cfg["atac_vocab"]) as f:
            vocab = json.load(f)
        log.info("atac vocab: loaded %d tokens from %s", len(vocab), cfg["atac_vocab"])
    else:
        names = read_peak_bed(cfg["peaks_bed"])["name"].tolist()
        vocab = build_vocab(names)
        log.info("atac vocab: rebuilt %d tokens from %s", len(vocab), cfg["peaks_bed"])
    return vocab

def load_chr_vocab(cfg):
    if cfg.get("chr_vocab"):
        with open(cfg["chr_vocab"]) as f:
            return json.load(f)
    return build_vocab(STD_CHROMS + CONTIGS_10X_2020A)

def fetch_checkpoint(cfg):
    if cfg.get("checkpoint"):
        return cfg["checkpoint"]
    else:
        print('No checkpoint specified! Clone https://huggingface.co/UCSC-VLAA/EpiFoundation and set "checkpoint" in the config to the path of the downloaded pretrain.pth file.')

def load_state_dict(path):
    state_dict = torch.load(path, map_location="cpu")
    if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]
    elif isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    out = {}
    for k, v in state_dict.items():
        for pre in ("module.", "_orig_mod."):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out

# ------------ Model building ------------
def build_model(cfg, atac_vocab, chr_vocab, device):
    repo = cfg["repo_dir"]
    sys.path.insert(0, os.path.dirname(repo))   # parent: makes "EpiFoundation.model..." findable (their __init__)
    sys.path.insert(0, repo)                    # repo: makes "model.performer" etc. findable (their other files)
    from model.EpiFoundation import EpiFoundation

    sd = load_state_dict(fetch_checkpoint(cfg))
    shape = lambda k: tuple(sd[k].shape)

    # vocab check: rows in the embedding tables must equal the vocab sizes we rebuilt
    n_atac_ckpt = shape("atac_emb.embedding.weight")[0]
    n_chr_ckpt = shape("chr_emb.embedding.weight")[0]
    if n_atac_ckpt != len(atac_vocab):
        raise SystemExit("atac vocab has %d tokens, checkpoint %d" % (len(atac_vocab), n_atac_ckpt))
    if n_chr_ckpt != len(chr_vocab):
        raise SystemExit("chr vocab has %d tokens, checkpoint %d" % (len(chr_vocab), n_chr_ckpt))
    for t in SPECIALS:
        assert atac_vocab[t] == SPECIALS.index(t) and chr_vocab[t] == SPECIALS.index(t)
    log.info("vocab check OK: atac %d, chr %d", n_atac_ckpt, n_chr_ckpt)

    # The released checkpoint was trained with batch labels (mvc_decoder input = 2*512 + 128),
    # although mini_atlas.yml says False -> read it from the weights. Only affects the RNA decoder,
    # not the [CLS] embedding.
    use_batch = "batch_emb.embedding.weight" in sd
    n_batch = shape("batch_emb.embedding.weight")[0] if use_batch else 13
    log.info("checkpoint uses batch labels: %s (%d batches)", use_batch, n_batch)

    c = MODEL_CFG
    model = EpiFoundation(
        num_class_cell=shape("cls_decoder.out_layer.weight")[0],
        num_rnas=shape("rna_emb.embedding.weight")[0],
        num_atacs=n_atac_ckpt,
        num_values=shape("mvc_decoder.fc2.weight")[0],
        num_chrs=n_chr_ckpt,
        embed_dim=c["embed_dim"], depth=c["depth"], heads=c["heads"], head_dim=c["head_dim"],
        encoder=c["encoder"], dropout=c["dropout"],
        pad_token_idx_atac=atac_vocab[PAD], pad_token_idx_rna=0,
        cell_emb_style=c["cell_emb_style"], mvc_arch_style=c["mvc_arch_style"],
        use_batch_labels=use_batch, batch_label_num=n_batch,
        use_chr_labels=True,
        transformer_backend=c["transformer_backend"], stage="pretrain",
    )

    # strict=True: every key and shape must match. Any leftover key means the model was built
    # differently from the checkpoint, so fail loudly instead of warning.
    model.load_state_dict(sd, strict=True)
    log.info("loaded all %d checkpoint tensors", len(sd))
    return model.to(device).eval()

@torch.no_grad()
def encode(model, ids, chrs, pad_id):
    pad_mask = ids.eq(pad_id)
    x = model.atac_emb(ids) + model.chr_emb(chrs)
    x = model.bn_atac(x.permute(0, 2, 1)).permute(0, 2, 1)
    x = model.encoder(x, src_key_padding_mask=pad_mask)
    return model.norm(x)[:, 0, :]

def self_test(cfg):
    """One forward pass on a toy cell (needs CUDA + flash-attn): checks checkpoint, vocab and model build."""
    atac_vocab, chr_vocab = load_atac_vocab(cfg), load_chr_vocab(cfg)
    model = build_model(cfg, atac_vocab, chr_vocab, torch.device("cuda"))
    ids  = torch.tensor([[2, 10, 11, 0, 0]], device="cuda")    # <cls>, two peaks, 2x pad
    chrs = torch.tensor([[2, 19, 19, 0, 0]], device="cuda")    # <cls>, chr1, chr1, pad
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = encode(model, ids, chrs, pad_id=0)
    print(emb.shape, emb.float().norm())                        # torch.Size([1, 512]), some positive number

# ------------ Inference ------------
def column_tokens(peak_names, atac_vocab, chr_vocab):
    missing = [n for n in peak_names if n not in atac_vocab]
    if missing:
        raise SystemExit("%d column names not in the atac vocab, e.g. %s" % (len(missing), missing[:5]))
    peak_ids = np.array([atac_vocab[n] for n in peak_names], dtype=np.int64)
    chr_ids = np.array([chr_vocab[n.split("-")[0]] for n in peak_names], dtype=np.int64)
    return peak_ids, chr_ids

def run_inference(model, Y, peak_ids, chr_ids, atac_vocab, chr_vocab, cfg, device):
    pad_a, pad_c = atac_vocab[PAD], chr_vocab[PAD]
    cls_a, cls_c = atac_vocab[CLS], chr_vocab[CLS]
    max_peaks = ATAC_MAX_LEN - 1
    seed = int(cfg.get("seed", 0))
    max_tokens = int(cfg.get("max_tokens_per_batch", 120000))
    use_amp = bool(cfg.get("amp", True))

    # sequence length per cell = open peaks (capped at 11,999) + 1 for <cls>
    lens = np.minimum(np.diff(Y.indptr), max_peaks) + 1


    order = np.argsort(-lens, kind="stable")
    n_trunc = int((np.diff(Y.indptr) > max_peaks).sum())

    out = np.zeros((Y.shape[0], MODEL_CFG["embed_dim"]), dtype=np.float32)
    i, t0, done = 0, time.time(), 0
    while i < len(order):
        L = int(lens[order[i]])
        bs = max(1, max_tokens // L)
        idx = order[i:i + bs]

        ids = np.full((len(idx), L), pad_a, dtype=np.int64)
        chrs = np.full((len(idx), L), pad_c, dtype=np.int64)
        ids[:, 0], chrs[:, 0] = cls_a, cls_c

        for r, cell in enumerate(idx):
            cols = Y.indices[Y.indptr[cell]:Y.indptr[cell + 1]]
            if len(cols) > max_peaks:
                rng = np.random.default_rng(seed + int(cell))
                cols = np.sort(rng.choice(cols, max_peaks, replace=False))
            ids[r, 1:1 + len(cols)] = peak_ids[cols]
            chrs[r, 1:1 + len(cols)] = chr_ids[cols]
        
        ids_t = torch.from_numpy(ids).to(device, non_blocking=True)
        chrs_t = torch.from_numpy(chrs).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            emb = encode(model, ids_t, chrs_t, pad_a)
        out[idx] = emb.float().cpu().numpy()
        i += len(idx)
        done += len(idx)
        if done // 10000 != (done - len(idx)) // 10000 or i >= len(order):     # every 10k cells, and at the end
            el = time.time() - t0
            log.info("  %d/%d cells, %.1f cells/s", done, len(order), done / max(el, 1e-6))
    return out


def process_dataset(ds, cfg, atac_vocab, chr_vocab, model, device):
    name = ds["name"]
    out_dir = os.path.join(cfg["output_dir"], name)
    os.makedirs(out_dir, exist_ok=True)

    a = ad.read_h5ad(ds["input_path"], backed="r")
    if ds.get("max_cells"):
        a = a[: int(ds["max_cells"])].to_memory()

    Y = sp.csr_matrix(a.X[:] if a.isbacked else a.X)      # load + make CSR
    Y.data[:] = 1; Y.eliminate_zeros()                    # binarize
    names = a.var["features"].astype(str).tolist() if "features" in a.var else list(map(str, a.var_names))

    peak_ids, chr_ids = column_tokens(names, atac_vocab, chr_vocab)
    emb = run_inference(model, Y, peak_ids, chr_ids, atac_vocab, chr_vocab, cfg, device)
    # The [CLS] state is saved as it is. It used to be scaled to unit length here, which no other model's
    # embeddings get; the state comes out of a LayerNorm, so its norms are already near-constant (22.47-22.51 on
    # our data). The scaling therefore left the scale-invariant scIB metrics unchanged, but shrank every feature
    # ~22.5x for the linear probe, which has a fixed learning rate and no standardisation, and cost it accuracy
    # and macro-F1 on both datasets.
    np.savez(
        os.path.join(out_dir, "embeddings.npz"),
        embeddings=emb.astype(np.float32),
        obs_names=np.asarray(a.obs_names, dtype=str)
    )
    pd.DataFrame({"n_open_peaks": np.diff(Y.indptr)}, index=a.obs_names).to_csv(
        os.path.join(out_dir, "coverage.csv")
    )
    log.info("saved %s %s -> %s", name, emb.shape, out_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--self-test", action="store_true", help="one toy forward pass, then exit")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    expand = lambda v: os.path.expandvars(v) if isinstance(v, str) else v       # ${DATA_ROOT} etc.
    cfg = {k: expand(v) for k, v in cfg.items()}
    cfg["datasets"] = [{k: expand(v) for k, v in ds.items()} for ds in cfg.get("datasets") or []]
    if args.self_test:
        return self_test(cfg)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("using device %s", device)

    atac_vocab, chr_vocab = load_atac_vocab(cfg), load_chr_vocab(cfg)
    model = build_model(cfg, atac_vocab, chr_vocab, device)

    for ds in cfg["datasets"]:
        process_dataset(ds, cfg, atac_vocab, chr_vocab, model, device)

if __name__ == "__main__":
    main()