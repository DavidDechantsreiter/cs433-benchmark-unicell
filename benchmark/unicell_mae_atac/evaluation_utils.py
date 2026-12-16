import csv
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

PAD_TOKEN_ID = 0
CLS_TOKEN_ID = 1
SEP_TOKEN_ID = 2
SENTINEL_LABELS = {"", "nan", "none", "null", "unk", "unknown", "unassigned"}
EMBEDDING_KEY = "X_embed"
LEIDEN_KEY = "leiden_zero_shot"
LEIDEN_NEIGHBORS_KEY = "leiden_gpu"
UMAP_NEIGHBORS_KEY = "umap_gpu"
DEFAULT_MIN_RESOLUTION = 0.05
DEFAULT_MAX_RESOLUTION = 3.0
DEFAULT_RESOLUTION_MAX_ITER = 30
EVAL_MANIFEST_VERSION = 2
# Recipes whose checkpoint["model"] is a plain EpiAgentPretrainModel encoder state
ENCODER_RECIPES = {"unicell_mae"}
# scib_metrics Benchmarker result column -> plot metric name
SCIB_METRIC_NAMES = (
    ("Isolated labels", "isolated_labels"),
    ("Leiden NMI", "leiden_nmi"),
    ("Leiden ARI", "leiden_ari"),
    ("Silhouette label", "silhouette_label"),
    ("cLISI", "clisi"),
    ("BRAS", "bras"),
    ("iLISI", "ilisi"),
    ("KBET", "kbet"),
    ("Graph connectivity", "graph_connectivity"),
    ("Batch correction", "batch_correction"),
    ("Bio conservation", "bio_conservation"),
    ("Total", "total"),
)
PLOT_METRIC_COLUMNS = ["model", "model_label", "dataset", "metric", "value"]
UNIT_METRIC_COLUMNS = ["model", "dataset", "unit", "num_cells", "num_cell_types", "num_batches"] + [name for _, name in SCIB_METRIC_NAMES]
# HDMA organ code -> (name, hue in degrees, saturation) for the zero-shot UMAP colors
HDMA_ORGANS = {
    "AG": ("Adrenal", 25, 0.40), "BR": ("Brain", 28, 0.85), "EY": ("Eye", 50, 0.85), "HT": ("Heart", 355, 0.75),
    "LI": ("Liver", 100, 0.65), "LU": ("Lung", 150, 0.65), "MU": ("Muscle", 188, 0.80), "SK": ("Skin", 215, 0.75),
    "SP": ("Spleen", 245, 0.65), "ST": ("Stomach", 275, 0.65), "TM": ("Thymus", 312, 0.70), "TR": ("Thyroid", 70, 0.40),
}
HDMA_BATCH_ORGAN_NAMES = {"Adr": "Adrenal"}
# HDMA author L1 cluster -> author L2 type (HDMA Table S2) -> curated cross-organ lineage
HDMA_HIERARCHY_PATH = Path(__file__).with_name("hdma_cell_type_hierarchy.tsv")
HDMA_LINEAGES = [
    "Neurons", "Neural progenitors & CNS glia", "Peripheral glia & melanocytes", "Epithelial", "Mesothelial",
    "Vascular endothelial", "Lymphatic endothelial", "Fibroblasts & stromal", "Smooth muscle & pericytes",
    "Skeletal muscle lineage", "Cardiomyocytes", "Myeloid", "Lymphoid", "Erythroid", "Megakaryocytes",
]


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, default=json_default)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def stable_hash(value):
    payload = json.dumps(value, sort_keys=True, default=json_default).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_fingerprint(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def validate_binary_adata(adata, expected_vocab_size, num_special_tokens=4):
    expected_features = int(expected_vocab_size) - int(num_special_tokens)
    if adata.n_vars != expected_features:
        raise ValueError(
            f"dataset has {adata.n_vars} cCREs, expected {expected_features}; "
            "old EpiAgent token IDs cannot be used with the Encode4 checkpoint"
        )
    return stable_hash([str(value) for value in adata.var_names])


def binary_csr(adata):
    from scipy import sparse

    matrix = adata.X.tocsr().copy() if sparse.issparse(adata.X) else sparse.csr_matrix(adata.X)
    matrix.data = np.ones_like(matrix.data, dtype=np.float32)
    matrix.eliminate_zeros()
    return matrix.astype(np.float32)


def accessible_tokens(matrix, row_index, num_special_tokens=4):
    row = matrix.getrow(int(row_index))
    return np.sort(row.indices.astype(np.int64)) + int(num_special_tokens)


def stratified_train_test_split(labels, test_fraction, seed):
    from sklearn.model_selection import train_test_split

    labels = np.asarray(labels).astype(str)
    indices = np.arange(labels.size)
    train, test = train_test_split(
        indices,
        test_size=float(test_fraction),
        stratify=labels,
        random_state=int(seed),
    )
    return {"train": train, "test": test}


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, default=json_default) + "\n")


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_rapids_singlecell():
    try:
        import rapids_singlecell as rsc
    except ImportError as exc:
        raise ImportError(
            "zero-shot evaluation requires rapids_singlecell for GPU neighbors"
        ) from exc
    return rsc


def load_leiden_utils():
    try:
        from scanpy import _utils as sc_utils
        from scanpy._utils.random import set_igraph_random_state
    except ImportError as exc:
        raise ImportError(
            "zero-shot evaluation requires scanpy Leiden utilities"
        ) from exc
    return sc_utils, set_igraph_random_state


def build_neighbors(adata, key_added):
    rsc = load_rapids_singlecell()
    rsc.pp.neighbors(
        adata,
        use_rep=EMBEDDING_KEY,
        algorithm="brute",
        key_added=key_added,
    )


def get_connectivities(adata, neighbors_key):
    neighbors = adata.uns[neighbors_key]
    return adata.obsp[neighbors["connectivities_key"]]


def leiden_membership(adjacency, resolution, seed):
    sc_utils, set_igraph_random_state = load_leiden_utils()
    graph = sc_utils.get_igraph_from_adjacency(adjacency, directed=False)
    with set_igraph_random_state(seed):
        partition = graph.community_leiden(
            weights="weight",
            resolution=float(resolution),
            objective_function="modularity",
            n_iterations=-1,
        )
    return np.asarray(partition.membership)


def count_leiden_clusters(adjacency, resolution, seed):
    membership = leiden_membership(adjacency, resolution, seed)
    return int(np.unique(membership).size)


def find_resolution_bracket(results, target_clusters, min_resolution, max_resolution):
    sorted_results = sorted(results, key=lambda item: item[0])
    for index in range(len(sorted_results) - 1):
        left_resolution, left_count = sorted_results[index]
        right_resolution, right_count = sorted_results[index + 1]
        if left_count < target_clusters < right_count:
            return left_resolution, right_resolution
        if left_count > target_clusters > right_count:
            return right_resolution, left_resolution

    best_resolution, best_count = min(
        sorted_results,
        key=lambda item: abs(item[1] - target_clusters),
    )
    if best_count < target_clusters:
        return best_resolution, float(max_resolution)
    if best_count > target_clusters:
        return float(min_resolution), best_resolution
    return float(min_resolution), float(max_resolution)


def find_leiden_resolution(
    adjacency,
    target_clusters,
    seed,
    min_resolution=DEFAULT_MIN_RESOLUTION,
    max_resolution=DEFAULT_MAX_RESOLUTION,
    resolution_steps=DEFAULT_RESOLUTION_MAX_ITER,
):
    min_resolution = float(min_resolution)
    max_resolution = float(max_resolution)
    resolution_steps = int(resolution_steps)
    if min_resolution < 0 or max_resolution <= min_resolution:
        raise ValueError("invalid Leiden resolution range")
    if resolution_steps < 2:
        raise ValueError("Leiden resolution steps must be at least two")
    coarse_steps = min(21, resolution_steps)
    coarse_resolutions = np.linspace(
        min_resolution,
        max_resolution,
        coarse_steps,
    )
    coarse_results = [
        (
            float(resolution),
            count_leiden_clusters(adjacency, resolution, seed),
        )
        for resolution in coarse_resolutions
    ]
    for resolution, cluster_count in coarse_results:
        if cluster_count == target_clusters:
            return resolution

    best_resolution, best_count = min(
        coarse_results,
        key=lambda item: abs(item[1] - target_clusters),
    )
    left, right = find_resolution_bracket(
        coarse_results,
        target_clusters,
        min_resolution,
        max_resolution,
    )
    for _ in range(resolution_steps - coarse_steps):
        resolution = left + (right - left) / 2.0
        cluster_count = count_leiden_clusters(adjacency, resolution, seed)
        if abs(cluster_count - target_clusters) < abs(best_count - target_clusters):
            best_resolution = resolution
            best_count = cluster_count
        if cluster_count == target_clusters:
            return resolution
        if cluster_count > target_clusters:
            right = resolution
        else:
            left = resolution
    return best_resolution


def run_zero_shot_leiden(
    adata,
    labels,
    seed,
    min_resolution=DEFAULT_MIN_RESOLUTION,
    max_resolution=DEFAULT_MAX_RESOLUTION,
    resolution_steps=DEFAULT_RESOLUTION_MAX_ITER,
):
    target_clusters = int(np.unique(labels).size)
    build_neighbors(adata, LEIDEN_NEIGHBORS_KEY)
    adjacency = get_connectivities(adata, LEIDEN_NEIGHBORS_KEY)
    resolution = find_leiden_resolution(
        adjacency,
        target_clusters,
        int(seed),
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        resolution_steps=resolution_steps,
    )
    membership = leiden_membership(adjacency, resolution, int(seed))
    adata.obs[LEIDEN_KEY] = membership.astype(str)
    return float(resolution), int(np.unique(membership).size)


def build_embedding_adata(embeddings, labels, batches, cell_ids=None):
    import anndata as ad
    import pandas as pd

    embeddings = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels).astype(str)
    batches = np.asarray(batches).astype(str)
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [num_cells, embedding_dim]")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings contain non-finite values")
    if labels.shape != batches.shape or labels.size != embeddings.shape[0]:
        raise ValueError("embeddings, labels, and batches have different cell counts")
    if np.unique(labels).size < 2:
        raise ValueError("zero-shot evaluation requires at least two cell types")
    if np.unique(batches).size < 2:
        raise ValueError("ASW_batch requires at least two batches")

    if cell_ids is None:
        cell_ids = [str(index) for index in range(labels.size)]
    if len(cell_ids) != labels.size:
        raise ValueError("cell_ids and embeddings have different cell counts")
    obs = pd.DataFrame(
        {
            "cell_type": labels,
            "batch": batches,
        },
        index=pd.Index([str(value) for value in cell_ids], name="cell_id"),
    )
    adata = ad.AnnData(
        X=np.zeros((labels.size, 0), dtype=np.float32),
        obs=obs,
    )
    adata.obsm[EMBEDDING_KEY] = embeddings
    return adata


def evaluate_embeddings(
    embeddings,
    labels,
    batches,
    seed=42,
    cell_ids=None,
    min_resolution=DEFAULT_MIN_RESOLUTION,
    max_resolution=DEFAULT_MAX_RESOLUTION,
    resolution_steps=DEFAULT_RESOLUTION_MAX_ITER,
):
    from scib_metrics import silhouette_batch
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    embeddings = np.array(embeddings, dtype=np.float32, order="C", copy=True)
    labels = np.asarray(labels).astype(str)
    batches = np.asarray(batches).astype(str)
    adata = build_embedding_adata(embeddings, labels, batches, cell_ids)
    target_clusters = int(np.unique(labels).size)
    resolution, cluster_count = run_zero_shot_leiden(
        adata,
        labels,
        int(seed),
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        resolution_steps=resolution_steps,
    )
    predicted = adata.obs[LEIDEN_KEY].astype(str).to_numpy()
    metrics = {
        "ari": float(adjusted_rand_score(labels, predicted)),
        "nmi": float(normalized_mutual_info_score(labels, predicted)),
        "asw_batch": float(silhouette_batch(embeddings, labels, batches)),
    }
    metadata = {
        "scope": "all_labeled_cells",
        "num_cells": int(len(labels)),
        "num_batches": int(np.unique(batches).size),
        "target_clusters": target_clusters,
        "leiden_clusters": cluster_count,
        "leiden_resolution": float(resolution),
        "leiden_min_resolution": float(min_resolution),
        "leiden_max_resolution": float(max_resolution),
        "leiden_resolution_steps": int(resolution_steps),
    }
    return metrics, metadata, adata


# ---- zero-shot UMAP plotting ----


def convert_srgb_to_lab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


# glasbey-style greedy max-min CIELAB palette; excludes grays, near-white and very dark colors
def build_distinct_palette(count, seed=7):
    from matplotlib.colors import to_hex

    candidates = np.random.default_rng(seed).random((40000, 3))
    lab = convert_srgb_to_lab(candidates)
    keep = (lab[:, 0] > 30) & (lab[:, 0] < 78) & (np.hypot(lab[:, 1], lab[:, 2]) > 30)
    candidates, lab = candidates[keep], lab[keep]
    min_distance = np.linalg.norm(lab - convert_srgb_to_lab(np.ones((1, 3))), axis=1)
    chosen = []
    for _ in range(count):
        index = int(np.argmax(min_distance))
        chosen.append(to_hex(candidates[index]))
        min_distance = np.minimum(min_distance, np.linalg.norm(lab - lab[index], axis=1))
    return chosen


# one hue per HDMA organ, lightness steps for its cell types
def build_organ_shades(code, count):
    import colorsys

    from matplotlib.colors import to_hex

    _, hue, saturation = HDMA_ORGANS[code]
    lightness = np.linspace(0.28, 0.74, count) if count > 1 else [0.48]
    return [to_hex(colorsys.hls_to_rgb(hue / 360, value, saturation)) for value in lightness]


# groups = [[(label, color or None for a bold header), ...], ...]; whole groups per column, columns padded to equal height
def pack_legend_columns(groups, ncol):
    rows = -(-sum(len(group) for group in groups) // ncol)
    while True:
        columns = [[]]
        for group in groups:
            if columns[-1] and len(columns[-1]) + len(group) > rows:
                columns.append([])
            columns[-1] += group
        if len(columns) <= ncol and all(len(column) <= rows for column in columns):
            break
        rows += 1
    columns += [[] for _ in range(ncol - len(columns))]
    return [entry for column in columns for entry in column + [("", None)] * (rows - len(column))]


# number labels at type medians, pushed apart when they collide, with a leader line back to the median
def draw_repelled_labels(axis, coordinates, labels, ordered_labels):
    import matplotlib.patheffects as patheffects

    anchors = np.array([np.median(coordinates[labels == label], axis=0) for label in ordered_labels])
    span = np.ptp(coordinates, axis=0).max()
    positions, min_gap = anchors.copy(), 0.035 * span
    for _ in range(300):
        delta = positions[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(delta, axis=2) + np.eye(len(positions))
        overlap = np.clip(min_gap - distance, 0, None) * (1 - np.eye(len(positions)))
        positions += 0.5 * (delta / distance[..., None] * overlap[..., None]).sum(axis=1)
    for index, (anchor, position) in enumerate(zip(anchors, positions)):
        if np.linalg.norm(position - anchor) > 0.01 * span:
            axis.plot([anchor[0], position[0]], [anchor[1], position[1]], color="#444444", linewidth=0.5)
        text = axis.text(position[0], position[1], str(index + 1), fontsize=6.5, fontweight="bold", ha="center", va="center", color="#222222")
        text.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="white")])


def save_umap_panel(coordinates, labels, color_map, entries, ncol, figsize, point_size, title, legend_title, output_path, numbered=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axis = plt.subplots(figsize=figsize)
    order = np.random.default_rng(0).permutation(len(labels))
    axis.scatter(
        coordinates[order, 0], coordinates[order, 1], c=[color_map[label] for label in labels[order]],
        s=point_size, linewidths=0, alpha=0.9, rasterized=True,
    )
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal", adjustable="datalim")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#9a9a9a")
        axis.spines[side].set_linewidth(0.6)
    axis.set_xlabel("UMAP 1", color="#555555")
    axis.set_ylabel("UMAP 2", color="#555555")
    if numbered is not None:
        draw_repelled_labels(axis, coordinates, labels, numbered)
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
    # entries = [(label, color or None for a bold header)]
    fontsize = 8 if len(entries) <= 12 else 7 if len(entries) <= 45 else 6
    handles = [
        Line2D([], [], linestyle="", marker="o" if color else "", markersize=5, markerfacecolor=color, markeredgewidth=0)
        for _, color in entries
    ]
    legend = axis.legend(
        handles, [label for label, _ in entries], loc="upper left", bbox_to_anchor=(1.02, 1.0), ncol=ncol,
        frameon=False, fontsize=fontsize, handletextpad=0.2, columnspacing=1.0, labelspacing=0.25, borderaxespad=0.0,
        title=legend_title, title_fontproperties={"weight": "bold", "size": fontsize + 1.5}, alignment="left",
    )
    for text, (_, color) in zip(legend.get_texts(), entries):
        if color is None:
            text.set_fontweight("bold")
    for suffix in (".png", ".pdf"):
        figure.savefig(output_path.with_suffix(suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


# writes umap_cell_type / umap_batch (+ umap_organ, umap_lineage, umap_organ_lineage for HDMA) as png and pdf into output_dir
def save_umap_plot(adata, output_dir, dataset_name, model_label, seed=42):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    rsc = load_rapids_singlecell()
    build_neighbors(adata, UMAP_NEIGHBORS_KEY)
    rsc.tl.umap(
        adata,
        init_pos="spectral",
        random_state=int(seed),
        neighbors_key=UMAP_NEIGHBORS_KEY,
    )
    coordinates = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    cell_types = adata.obs["cell_type"].astype(str).to_numpy()
    batches = adata.obs["batch"].astype(str).to_numpy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    point_size = float(np.clip(55000 / len(cell_types), 0.3, 6.0))
    type_title = f"{dataset_name} · cell type ({np.unique(cell_types).size} types, {len(cell_types):,} cells) · {model_label}"
    batch_title = f"{dataset_name} · batch ({np.unique(batches).size} batches) · {model_label}"

    if dataset_name == "HDMA":
        # labels are author L2 "<organ> <type>" (cell_type_L2) or L1 "<organ code>_<cluster index>_<name>" (cell_type_L1);
        # hierarchy rows sorted by organ code, then cluster index
        present_types = set(cell_types)
        with HDMA_HIERARCHY_PATH.open("r", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file, delimiter="\t") if present_types & {row["L1_annot"], row["L2_annot"]}]
        label_rows = {row[key]: row for row in rows for key in ("L1_annot", "L2_annot")}
        l2_types = np.asarray([label_rows[label]["L2_annot"] for label in cell_types])
        # L2 label format: "<organ> <type>", organ is a single word; per organ, L2 types in first-cluster order
        type_color, type_groups = {}, []
        for code, (organ, _, _) in HDMA_ORGANS.items():
            organ_types = list(dict.fromkeys(row["L2_annot"] for row in rows if row["L1_annot"].startswith(f"{code}_")))
            type_color.update(zip(organ_types, build_organ_shades(code, len(organ_types))))
            type_groups.append([(organ, None)] + [(label.split(" ", 1)[1], type_color[label]) for label in organ_types])
        save_umap_panel(
            coordinates, l2_types, type_color, pack_legend_columns(type_groups, 4), 4, (7.5, 7.5), point_size,
            f"{dataset_name} · cell type L2 ({len(type_color)} types, {len(cell_types):,} cells) · {model_label}",
            "Cell type (author L2, grouped by organ)", output_dir / "umap_cell_type",
        )
        organ_color = {organ: build_organ_shades(code, 1)[0] for code, (organ, _, _) in HDMA_ORGANS.items()}
        organs = np.asarray([HDMA_ORGANS[label_rows[label]["L1_annot"].split("_", 1)[0]][0] for label in cell_types])
        save_umap_panel(
            coordinates, organs, organ_color, list(organ_color.items()), 1, (7.5, 7.5), point_size,
            f"{dataset_name} · organ ({len(cell_types):,} cells) · {model_label}", "Organ", output_dir / "umap_organ",
        )
        lineages = np.asarray([label_rows[label]["lineage"] for label in cell_types])
        lineage_color = dict(zip(HDMA_LINEAGES, build_distinct_palette(len(HDMA_LINEAGES))))
        save_umap_panel(
            coordinates, lineages, lineage_color, list(lineage_color.items()), 1, (7.5, 7.5), point_size,
            f"{dataset_name} · cross-organ lineage ({len(HDMA_LINEAGES)} classes, {len(cell_types):,} cells) · {model_label}",
            "Lineage (curated from author L2)", output_dir / "umap_lineage",
        )
        # organ x lineage, nested between cell types and organs; one hue per organ as in the cell type figure
        organ_lineages = np.asarray([f"{organ} · {lineage}" for organ, lineage in zip(organs, lineages)])
        present, organ_lineage_color, organ_lineage_groups = set(organ_lineages), {}, []
        for code, (organ, _, _) in HDMA_ORGANS.items():
            organ_keys = [(lineage, f"{organ} · {lineage}") for lineage in HDMA_LINEAGES if f"{organ} · {lineage}" in present]
            organ_lineage_color.update(zip([key for _, key in organ_keys], build_organ_shades(code, len(organ_keys))))
            organ_lineage_groups.append([(organ, None)] + [(lineage, organ_lineage_color[key]) for lineage, key in organ_keys])
        save_umap_panel(
            coordinates, organ_lineages, organ_lineage_color, pack_legend_columns(organ_lineage_groups, 3), 3, (7.5, 7.5), point_size,
            f"{dataset_name} · organ × lineage ({len(organ_lineage_color)} groups, {len(cell_types):,} cells) · {model_label}",
            "Lineage within organ (curated from author L2)", output_dir / "umap_organ_lineage",
        )
        # batch label format: "<sample>_<lane>_<Organ>_PCW<week>"
        batch_organ = {label: HDMA_BATCH_ORGAN_NAMES.get(label.split("_")[2], label.split("_")[2]) for label in set(batches)}
        ordered = sorted(batch_organ, key=lambda label: (batch_organ[label], label))
        batch_color = dict(zip(ordered, build_distinct_palette(len(ordered))))
        batch_groups = [
            [(organ, None)] + [(label, batch_color[label]) for label in ordered if batch_organ[label] == organ]
            for organ in sorted(set(batch_organ.values()))
        ]
        save_umap_panel(
            coordinates, batches, batch_color, pack_legend_columns(batch_groups, 3), 3, (7.5, 7.5), point_size,
            batch_title, "Batch (sample, grouped by organ)", output_dir / "umap_batch",
        )
        return

    ordered_types = sorted(set(cell_types))
    type_color = dict(zip(ordered_types, build_distinct_palette(len(ordered_types))))
    save_umap_panel(
        coordinates, cell_types, type_color,
        [(f"{index + 1}  {label}", type_color[label]) for index, label in enumerate(ordered_types)],
        -(-len(ordered_types) // 50), (6.5, 6.5), point_size, type_title, "Cell type", output_dir / "umap_cell_type",
        numbered=ordered_types if len(ordered_types) <= 40 else None,
    )
    ordered_batches = sorted(set(batches))
    batch_color = dict(zip(ordered_batches, build_distinct_palette(len(ordered_batches))))
    save_umap_panel(
        coordinates, batches, batch_color, [(label, batch_color[label]) for label in ordered_batches],
        -(-len(ordered_batches) // 50), (6.5, 6.5), point_size, batch_title, "Batch", output_dir / "umap_batch",
    )


def load_zero_shot_config(config_path):
    import yaml

    config_path = Path(os.path.expandvars(str(config_path))).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    for key in ("output_path", "datasets"):
        if key not in config:
            raise KeyError(f"missing required zero-shot config key: {key}")

    config["config_path"] = str(config_path)
    for key, value in list(config.items()):
        if key.endswith("_path") and isinstance(value, str):
            path = Path(os.path.expandvars(value)).expanduser()
            config[key] = str(
                path if path.is_absolute() else (config_path.parent / path).resolve()
            )
    for dataset in config["datasets"]:
        input_path = Path(os.path.expandvars(dataset["input_path"])).expanduser()
        dataset["input_path"] = str(
            input_path
            if input_path.is_absolute()
            else (config_path.parent / input_path).resolve()
        )
    return config


def load_evaluation_data(dataset, expected_num_features):
    import anndata as ad

    input_path = Path(dataset["input_path"])
    label_key = dataset.get("label_key", "cell_type")
    batch_key = dataset.get("batch_key", "Batch (HSC)")
    adata = ad.read_h5ad(input_path)
    if adata.n_vars != int(expected_num_features):
        raise ValueError(
            f"{input_path} has {adata.n_vars} features, "
            f"expected {expected_num_features}"
        )
    for key in (label_key, batch_key):
        if key not in adata.obs:
            raise KeyError(f"obs column {key!r} is absent from {input_path}")

    labels = adata.obs[label_key]
    keep = ~labels.isna()
    keep &= ~labels.astype(str).str.strip().str.lower().isin(SENTINEL_LABELS)
    if not bool(np.all(keep)):
        print(f"[filter] {dataset['name']}: removing {int((~keep).sum())} cells")
        adata = adata[keep.to_numpy()].copy()
    if adata.n_obs == 0:
        raise ValueError(f"{dataset['name']} has no labeled cells")
    batch_labels = adata.obs[batch_key]
    invalid_batches = batch_labels.isna()
    invalid_batches |= (
        batch_labels.astype(str).str.strip().str.lower().isin(SENTINEL_LABELS)
    )
    if invalid_batches.any():
        raise ValueError(f"{dataset['name']} contains missing batch labels")
    return adata, label_key, batch_key


# raw embeddings scored by scib_metrics Benchmarker (Leiden NMI/ARI, BRAS, no PCR; total = 0.6 bio + 0.4 batch)
# HDMA labels are author L2 "<organ> <type>": every organ is one unit, dataset metrics are the unweighted organ mean
def evaluate_integration(embeddings, labels, batches, dataset, n_jobs=8):
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    embeddings = np.array(embeddings, dtype=np.float32, order="C", copy=True)
    labels = np.asarray(labels).astype(str)
    batches = np.asarray(batches).astype(str)
    if dataset == "hdma":
        units = np.asarray([label.split(" ", 1)[0] for label in labels])
        assert np.unique(units).size == len(HDMA_ORGANS)
    else:
        units = np.full(labels.size, dataset)
    unit_rows = []
    for unit in np.unique(units).tolist():
        selected = units == unit
        adata = build_embedding_adata(embeddings[selected], labels[selected], batches[selected])
        # PCR comparison is off, so the pre-integrated key is only set to skip the PCA on the empty adata.X
        benchmarker = Benchmarker(
            adata,
            batch_key="batch",
            label_key="cell_type",
            embedding_obsm_keys=[EMBEDDING_KEY],
            bio_conservation_metrics=BioConservation(
                nmi_ari_cluster_labels_kmeans=False,
                nmi_ari_cluster_labels_leiden={"n_jobs": n_jobs},
            ),
            batch_correction_metrics=BatchCorrection(pcr_comparison=False),
            pre_integrated_embedding_obsm_key=EMBEDDING_KEY,
            progress_bar=False,
        )
        benchmarker.prepare()
        benchmarker.benchmark()
        results = benchmarker.get_results(min_max_scale=False).loc[EMBEDDING_KEY]
        row = {
            "unit": unit,
            "num_cells": int(selected.sum()),
            "num_cell_types": int(adata.obs["cell_type"].nunique()),
            "num_batches": int(adata.obs["batch"].nunique()),
            **{name: float(results[column]) for column, name in SCIB_METRIC_NAMES},
        }
        unit_rows.append(row)
        print(f"[scib] {dataset}/{unit} {json.dumps(row)}", flush=True)
    metrics = {name: float(np.mean([row[name] for row in unit_rows])) for _, name in SCIB_METRIC_NAMES}
    return metrics, unit_rows


# results: {dataset: {"metrics": ..., "units": ...}}; writes <path> (plot rows) and unit_metrics.csv next to it
def save_integration_metrics(path, results, method, method_label):
    path = Path(path)
    rows = [
        {"model": method, "model_label": method_label, "dataset": dataset, "metric": metric, "value": value}
        for dataset, result in results.items()
        for metric, value in result["metrics"].items()
    ]
    unit_rows = [{"model": method, "dataset": dataset, **row} for dataset, result in results.items() for row in result["units"]]
    write_csv(path, rows, PLOT_METRIC_COLUMNS)
    write_csv(path.with_name("unit_metrics.csv"), unit_rows, UNIT_METRIC_COLUMNS)
    print(f"[save] metrics -> {path}", flush=True)


def prepare_zero_shot_suite(config):
    import anndata as ad

    defaults = config.get("data", {})
    root = Path(config["eval_data_root"]) / "zero_shot"
    root.mkdir(parents=True, exist_ok=True)
    datasets = []
    for dataset in config.get("zero_shot", {}).get("datasets", []):
        merged = {**defaults, **dataset}
        output_dir = root / merged["name"]
        manifest_path = output_dir / "manifest.json"
        source = Path(merged["input_path"])
        expected = {
            "manifest_version": EVAL_MANIFEST_VERSION,
            "task": "zero_shot",
            "dataset": merged.get("dataset_name", merged["name"]),
            "source": file_fingerprint(source),
            "label_key": merged.get("label_key", "cell_type"),
            "batch_key": merged.get("batch_key", "Batch (HSC)"),
            "expected_vocab_size": int(merged["expected_vocab_size"]),
            "num_special_tokens": int(merged.get("num_special_tokens", 4)),
        }
        if output_dir.is_dir():
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"prepared dataset directory has no manifest: {output_dir}"
                )
            manifest = read_json(manifest_path)
            mismatched = [
                key
                for key, value in expected.items()
                if manifest.get(key) != value
            ]
            if mismatched:
                raise ValueError(
                    f"prepared zero-shot dataset {merged['name']} has stale "
                    f"settings: {mismatched}"
                )
            datasets.append(
                {
                    "name": merged["name"],
                    "manifest_path": str(manifest_path),
                }
            )
            continue

        adata = ad.read_h5ad(source)
        feature_hash = validate_binary_adata(
            adata,
            merged["expected_vocab_size"],
            merged.get("num_special_tokens", 4),
        )
        label_key = merged.get("label_key", "cell_type")
        batch_key = merged.get("batch_key", "Batch (HSC)")
        if label_key not in adata.obs:
            raise KeyError(f"cell-type column {label_key!r} is absent from {source}")
        if batch_key not in adata.obs:
            raise KeyError(f"batch column {batch_key!r} is absent from {source}")
        labels = np.asarray(adata.obs[label_key].astype(str))
        batch_values = adata.obs[batch_key]
        if batch_values.isna().any():
            raise ValueError(f"batch column {batch_key!r} contains missing values")
        batches = np.asarray(adata.obs[batch_key].astype(str))
        if any(batch.strip().lower() in SENTINEL_LABELS for batch in batches):
            raise ValueError(f"batch column {batch_key!r} contains missing values")
        keep = np.array([
            label.strip().lower() not in SENTINEL_LABELS
            for label in labels
        ])
        rows = np.flatnonzero(keep)
        matrix = binary_csr(adata)
        records_path = output_dir / "records.jsonl"
        records = (
            {
                "cell_id": str(adata.obs_names[row]),
                "row_index": int(row),
                "token_ids": accessible_tokens(
                    matrix,
                    row,
                    merged.get("num_special_tokens", 4),
                ),
                "cell_type": labels[row],
                "batch": batches[row],
            }
            for row in rows
        )
        write_jsonl(records_path, records)
        manifest = {
            **expected,
            "feature_order_hash": feature_hash,
            "cell_id_hash": stable_hash([str(value) for value in adata.obs_names]),
            "classes": sorted(set(labels[rows].tolist())),
            "batches": sorted(set(batches[rows].tolist())),
            "records_path": str(records_path),
            "num_cells": int(rows.size),
        }
        manifest["manifest_hash"] = stable_hash(manifest)
        write_json(manifest_path, manifest)
        datasets.append({"name": merged["name"], "manifest_path": str(manifest_path)})
    suite = {
        "manifest_version": EVAL_MANIFEST_VERSION,
        "datasets": datasets,
    }
    write_json(root / "suite_manifest.json", suite)
    return suite


def prepare_supervised_fine_tune_cell_type_suite(config):
    import anndata as ad

    defaults = {
        **config.get("data", {}),
        **config.get("supervised_fine_tune_cell_type", {}),
    }
    root = Path(config["eval_data_root"]) / "supervised_fine_tune_cell_type"
    root.mkdir(parents=True, exist_ok=True)
    datasets = []
    for dataset in config.get("supervised_fine_tune_cell_type", {}).get(
        "training_datasets",
        [],
    ):
        merged = {**defaults, **dataset}
        output_dir = root / merged["name"]
        manifest_path = output_dir / "manifest.json"
        source = Path(merged["input_path"])
        expected = {
            "manifest_version": EVAL_MANIFEST_VERSION,
            "task": "supervised_fine_tune_cell_type",
            "dataset": merged.get("dataset_name", merged["name"]),
            "source": file_fingerprint(source),
            "label_key": merged.get("label_key", "cell_type"),
            "seed": int(merged.get("seed", 42)),
            "test_fraction": float(merged.get("test_fraction", 0.33)),
            "expected_vocab_size": int(merged["expected_vocab_size"]),
            "num_special_tokens": int(merged.get("num_special_tokens", 4)),
            "min_cells_per_class": int(merged.get("min_cells_per_class", 1)),
        }
        if output_dir.is_dir():
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"prepared dataset directory has no manifest: {output_dir}"
                )
            manifest = read_json(manifest_path)
            mismatched = [
                key
                for key, value in expected.items()
                if manifest.get(key) != value
            ]
            if mismatched:
                raise ValueError(
                    f"prepared supervised dataset {merged['name']} has stale "
                    f"settings: {mismatched}"
                )
            datasets.append(
                {
                    "name": merged["name"],
                    "manifest_path": str(manifest_path),
                }
            )
            continue
        adata = ad.read_h5ad(source)
        feature_hash = validate_binary_adata(
            adata,
            merged["expected_vocab_size"],
            merged.get("num_special_tokens", 4),
        )
        label_key = merged.get("label_key", "cell_type")
        if label_key not in adata.obs:
            raise KeyError(f"cell-type column {label_key!r} is absent from {source}")
        labels = np.asarray(adata.obs[label_key].astype(str))
        keep = np.array([
            label.strip().lower() not in SENTINEL_LABELS
            for label in labels
        ])
        min_cells = expected["min_cells_per_class"]
        if min_cells < 1:
            raise ValueError("min_cells_per_class must be positive")
        valid_labels, valid_counts = np.unique(labels[keep], return_counts=True)
        retained_labels = set(valid_labels[valid_counts >= min_cells].tolist())
        keep &= np.array([label in retained_labels for label in labels])
        kept_rows = np.flatnonzero(keep)
        if kept_rows.size == 0:
            raise ValueError(f"{merged['name']} has no supervised cells")
        filtered_labels, filtered_counts = np.unique(
            labels[~keep],
            return_counts=True,
        )
        splits_local = stratified_train_test_split(
            labels[kept_rows],
            merged.get("test_fraction", 0.33),
            merged.get("seed", 42),
        )
        matrix = binary_csr(adata)
        split_files = {}
        split_counts = {}
        for split, local_rows in splits_local.items():
            rows = kept_rows[local_rows]
            split_path = output_dir / f"{split}.jsonl"
            records = (
                {
                    "cell_id": str(adata.obs_names[row]),
                    "row_index": int(row),
                    "token_ids": accessible_tokens(
                        matrix,
                        row,
                        merged.get("num_special_tokens", 4),
                    ),
                    "cell_type": labels[row],
                }
                for row in rows
            )
            write_jsonl(split_path, records)
            split_files[split] = str(split_path)
            split_counts[split] = int(rows.size)
        manifest = {
            **expected,
            "feature_order_hash": feature_hash,
            "cell_id_hash": stable_hash([str(value) for value in adata.obs_names]),
            "classes": sorted(set(labels[kept_rows].tolist())),
            "num_source_cells": int(adata.n_obs),
            "num_filtered_cells": int(adata.n_obs - kept_rows.size),
            "filtered_label_counts": {
                str(label): int(count)
                for label, count in zip(filtered_labels, filtered_counts)
            },
            "splits": split_files,
            "split_counts": split_counts,
        }
        manifest["manifest_hash"] = stable_hash(manifest)
        write_json(manifest_path, manifest)
        datasets.append({"name": merged["name"], "manifest_path": str(manifest_path)})
    suite = {
        "manifest_version": EVAL_MANIFEST_VERSION,
        "datasets": datasets,
    }
    write_json(root / "suite_manifest.json", suite)
    return suite


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def check_ccre_frequency(task_config, checkpoint, label="task"):
    """The cCRE prior (query sampling, logit correction, held-out stratification) must be the one the checkpoint was
    pretrained with, i.e. its corpus' meta/ccre_document_frequency.npy; different corpora have different priors.

    Compares file contents (sha256), so a pinned copy of the checkpoint's file passes. Raises on a mismatch unless
    the task sets allow_frequency_mismatch: true. Returns a record for metrics.json."""
    task_path = Path(task_config["ccre_frequency_path"]).expanduser()
    trained_path = (checkpoint.get("config", {}).get("data", {}) or {}).get("ccre_frequency_path")
    record = {"task_prior": str(task_path), "task_prior_sha256": _sha256(task_path), "checkpoint_prior": trained_path}
    if not trained_path:
        record["status"] = "checkpoint records no prior"
    elif not Path(trained_path).is_file():
        record["status"] = "checkpoint prior unreadable; not checked"
    else:
        record["checkpoint_prior_sha256"] = _sha256(trained_path)
        record["status"] = "match" if record["checkpoint_prior_sha256"] == record["task_prior_sha256"] else "MISMATCH"
    print(f"[{label}] cCRE prior check: {record['status']} (task {task_path}; checkpoint {trained_path})", flush=True)
    if record["status"] == "MISMATCH" and not task_config.get("allow_frequency_mismatch", False):
        raise ValueError(
            f"{label}: ccre_frequency_path {task_path} differs from the checkpoint's pretraining prior {trained_path}. "
            "Use the checkpoint corpus' meta/ccre_document_frequency.npy (or set allow_frequency_mismatch: true)."
        )
    return record


def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    required = ("recipe", "global_step", "epoch", "model", "config")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint missing required keys: {missing}")
    if checkpoint["recipe"] not in ENCODER_RECIPES:
        raise ValueError(f"unsupported encoder recipe: {checkpoint['recipe']!r}")
    return checkpoint


def load_encoder(checkpoint_path, checkpoint_state="model", device="cuda"):
    from omegaconf import OmegaConf

    from models.epiagent_borzoi.modeling_epiagent import EpiAgentPretrainModel

    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint_state not in checkpoint:
        raise KeyError(f"checkpoint has no {checkpoint_state!r} encoder state")
    model_config = OmegaConf.create(checkpoint["config"]["model"])
    encoder = EpiAgentPretrainModel(model_config)
    encoder.load_state_dict(checkpoint[checkpoint_state], strict=True)
    device = torch.device(device)
    encoder.to(device)
    encoder.embedder.prepare_gpu_lookup(device)
    return encoder, model_config, checkpoint, device


# CLS-only MAE heads; only decoder.* / output_head.* are loaded, so the CLS-only decoder of a checkpoint that also
# carries other heads (e.g. a context decoder) loads as well and the rest is ignored
def load_mae_model(checkpoint_path, checkpoint_state="model", device="cuda"):
    from models.unicell_mae_atac.objective import MAEATACObjectiveHeads

    encoder, model_config, checkpoint, device = load_encoder(
        checkpoint_path,
        checkpoint_state=checkpoint_state,
        device=device,
    )
    if "heads" not in checkpoint:
        raise KeyError("checkpoint has no MAE objective heads")
    heads = MAEATACObjectiveHeads(
        embedding_dim=int(model_config.embedding_dim),
        decoder_num_layers=int(model_config.get("decoder_num_layers", 2)),
        decoder_intermediate_size=model_config.get("decoder_intermediate_size"),
        dropout=float(model_config.get("dropout", 0.0)),
        decoder_bias=bool(model_config.get("decoder_bias", False)),
    )
    checkpoint_heads = checkpoint["heads"]
    current_heads = heads.state_dict()
    compatible_heads = {
        name: parameter
        for name, parameter in checkpoint_heads.items()
        if name in current_heads and current_heads[name].shape == parameter.shape
    }
    missing_heads = set(current_heads) - set(compatible_heads)
    if missing_heads:
        raise ValueError(
            "checkpoint is missing compatible MAE head parameters: "
            f"{sorted(missing_heads)}"
        )
    heads.load_state_dict(compatible_heads, strict=True)
    heads.to(device)
    return encoder, heads, model_config, checkpoint, device


def collate_cell_records(records, max_accessible_tokens=8190, seed=0):
    rng = np.random.default_rng(seed)
    sequences = []
    for record in records:
        token_ids = np.asarray(record["token_ids"], dtype=np.int64)
        if token_ids.size > int(max_accessible_tokens):
            positions = np.sort(
                rng.choice(token_ids.size, int(max_accessible_tokens), replace=False)
            )
            token_ids = token_ids[positions]
        sequences.append(torch.tensor([CLS_TOKEN_ID, *token_ids, SEP_TOKEN_ID]))
    return {
        "input_ids": pad_sequence(sequences, batch_first=True, padding_value=PAD_TOKEN_ID),
        "attention_mask": pad_sequence(
            [torch.ones_like(sequence) for sequence in sequences],
            batch_first=True,
            padding_value=0,
        ),
    }


def move_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def extract_embeddings(encoder, records, device, batch_size=64, max_accessible_tokens=8190, seed=0):
    encoder.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(records), int(batch_size)):
            batch = collate_cell_records(
                records[start:start + int(batch_size)],
                max_accessible_tokens=max_accessible_tokens,
                seed=int(seed) + start,
            )
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                embedding = encoder.extract_representation(batch)
            outputs.append(embedding.float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def extract_matrix_embeddings(
    encoder,
    matrix,
    rows,
    device,
    batch_size=64,
    max_accessible_tokens=8190,
    num_special_tokens=4,
    seed=0,
):
    rows = np.asarray(rows, dtype=np.int64)
    embeddings = []
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, rows.size, int(batch_size)):
            batch_rows = rows[start:start + int(batch_size)]
            records = [
                {
                    "token_ids": accessible_tokens(
                        matrix,
                        row,
                        num_special_tokens,
                    ),
                }
                for row in batch_rows
            ]
            batch = move_batch(
                collate_cell_records(
                    records,
                    max_accessible_tokens=max_accessible_tokens,
                    seed=int(seed) + start,
                ),
                device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                output = encoder.extract_representation(batch)
            embeddings.append(output.float().cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def tfidf_batch(matrix, rows, peak_indices, inverse_frequency):
    rows = np.asarray(rows, dtype=np.int64)
    batch_matrix = matrix[rows]
    row_sums = np.asarray(batch_matrix.sum(axis=1), dtype=np.float64).reshape(-1)
    if np.any(row_sums <= 0):
        raise ValueError("TF-IDF is undefined for cells with zero total accessibility")
    values = batch_matrix[:, peak_indices].toarray().astype(np.float32)
    values *= np.reciprocal(row_sums).astype(np.float32)[:, None]
    values *= inverse_frequency[None, :]
    np.log1p(10000.0 * values, out=values)
    return values


class CellCcreCollator:
    def __init__(
        self,
        matrix,
        vocab_size,
        max_accessible_tokens=8190,
        max_query_accessible_tokens=8190,
        num_special_tokens=4,
        seed=0,
    ):
        self.matrix = matrix
        self.vocab_size = int(vocab_size)
        self.max_accessible_tokens = int(max_accessible_tokens)
        self.max_query_accessible_tokens = int(max_query_accessible_tokens)
        self.num_special_tokens = int(num_special_tokens)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

    def set_epoch(self, epoch):
        self.rng = np.random.default_rng(self.seed + int(epoch))

    def __call__(self, records):
        sequences = []
        query_ids = []
        query_labels = []
        for record in records:
            source_ids = accessible_tokens(
                self.matrix,
                record["source_row"],
                self.num_special_tokens,
            )
            if source_ids.size > self.max_accessible_tokens:
                positions = np.sort(
                    self.rng.choice(
                        source_ids.size,
                        self.max_accessible_tokens,
                        replace=False,
                    )
                )
                source_ids = source_ids[positions]
            sequences.append(
                torch.tensor([CLS_TOKEN_ID, *source_ids, SEP_TOKEN_ID])
            )

            target_ids = accessible_tokens(
                self.matrix,
                record["target_row"],
                self.num_special_tokens,
            )
            full_target_set = set(target_ids.tolist())
            if target_ids.size > self.max_query_accessible_tokens:
                positions = np.sort(
                    self.rng.choice(
                        target_ids.size,
                        self.max_query_accessible_tokens,
                        replace=False,
                    )
                )
                target_ids = target_ids[positions]
            excluded = set(full_target_set)
            negatives = []
            draw_size = max(target_ids.size * 2, 16)
            while len(negatives) < target_ids.size:
                candidates = self.rng.integers(
                    self.num_special_tokens,
                    self.vocab_size,
                    size=draw_size,
                )
                for candidate in candidates:
                    candidate = int(candidate)
                    if candidate in excluded:
                        continue
                    excluded.add(candidate)
                    negatives.append(candidate)
                    if len(negatives) == target_ids.size:
                        break
            cell_query_ids = torch.tensor(
                [*target_ids, *negatives],
                dtype=torch.long,
            )
            cell_query_labels = torch.cat((
                torch.ones(target_ids.size, dtype=torch.float32),
                torch.zeros(len(negatives), dtype=torch.float32),
            ))
            query_ids.append(cell_query_ids)
            query_labels.append(cell_query_labels)

        return {
            "input_ids": pad_sequence(
                sequences,
                batch_first=True,
                padding_value=PAD_TOKEN_ID,
            ),
            "attention_mask": pad_sequence(
                [torch.ones_like(sequence) for sequence in sequences],
                batch_first=True,
                padding_value=0,
            ),
            "query_input_ids": pad_sequence(
                query_ids,
                batch_first=True,
                padding_value=PAD_TOKEN_ID,
            ),
            "query_attention_mask": pad_sequence(
                [torch.ones_like(ids) for ids in query_ids],
                batch_first=True,
                padding_value=0,
            ),
            "query_labels": pad_sequence(
                query_labels,
                batch_first=True,
                padding_value=-1.0,
            ),
            "cca_pair_ids": query_ids,
        }


class OspCollator(CellCcreCollator):
    def __call__(self, records):
        batch = super().__call__(records)
        batch["per_mask"] = torch.tensor(
            [record["use_per"] for record in records],
            dtype=torch.bool,
        )
        return batch


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        cross_entropy = torch.nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
        )
        probability = torch.exp(-cross_entropy)
        return (
            self.alpha
            * (1.0 - probability) ** self.gamma
            * cross_entropy
        ).mean()


class OspClassifier(nn.Module):
    def __init__(self, embedding_dim, dropout=0.25):
        super().__init__()
        self.fc1 = nn.Linear(int(embedding_dim), 256)
        self.layer_norm1 = nn.LayerNorm(256)
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(256, 128)
        self.gelu = nn.GELU()
        self.layer_norm2 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, embeddings):
        hidden = self.dropout(self.layer_norm1(self.fc1(embeddings)))
        hidden = self.layer_norm2(self.gelu(self.fc2(hidden)))
        return self.fc3(hidden)


class UniCellOspModel(nn.Module):
    def __init__(self, encoder, mae_heads, embedding_dim, num_outputs):
        super().__init__()
        self.encoder = encoder
        self.mae_heads = mae_heads
        self.per_embedding = nn.Parameter(torch.empty(int(embedding_dim)))
        self.signal_decoder = nn.Linear(int(embedding_dim), int(num_outputs))
        nn.init.trunc_normal_(self.per_embedding, mean=0.0, std=0.02)

    def encode(self, batch):
        input_ids = batch["input_ids"]
        pair_ids = batch.get("cca_pair_ids")
        if pair_ids:
            repeated_ids = torch.cat(pair_ids).to(
                device=input_ids.device,
                dtype=torch.long,
                non_blocking=True,
            )
            token_embeddings, query_embeddings = self.encoder.embedder(
                input_ids,
                repeat_ids=repeated_ids,
            )
        else:
            token_embeddings = self.encoder.embedder(input_ids)
            query_embeddings = None
        per_mask = batch["per_mask"].bool()
        first_embeddings = torch.where(
            per_mask[:, None],
            self.per_embedding.to(token_embeddings.dtype)[None, :],
            token_embeddings[:, 0],
        )
        token_embeddings = torch.cat(
            (first_embeddings[:, None], token_embeddings[:, 1:]),
            dim=1,
        )
        if self.encoder.token_injector is not None:
            if query_embeddings is None:
                token_embeddings = self.encoder.token_injector(
                    input_ids,
                    token_embeddings,
                )
            else:
                token_embeddings, query_embeddings = self.encoder.token_injector(
                    input_ids,
                    token_embeddings,
                    repeat_ids=repeated_ids,
                    repeat_embeddings=query_embeddings,
                )
        hidden = self.encoder.encoder(
            token_embeddings,
            key_padding_mask=batch["attention_mask"].bool(),
        )
        return hidden, query_embeddings

    def forward(self, batch):
        hidden, query_embeddings = self.encode(batch)
        cell_embeddings = hidden[:, 0].float()
        return {
            "hidden": hidden,
            "query_embeddings": query_embeddings,
            "signals": self.signal_decoder(cell_embeddings),
        }


def classification_metrics(labels, predictions):
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def pearson_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2 or np.std(y_true[valid]) == 0 or np.std(y_pred[valid]) == 0:
        return float("nan")
    return float(np.corrcoef(y_true[valid], y_pred[valid])[0, 1])


def ot_pair_rows(
    source_rows,
    target_rows,
    embeddings,
    num_itermax=200000,
    metric="cosine",
):
    import ot

    source_rows = np.asarray(source_rows, dtype=np.int64)
    target_rows = np.asarray(target_rows, dtype=np.int64)
    if source_rows.size == 0 or target_rows.size == 0:
        return []
    distance = ot.dist(
        embeddings[target_rows],
        embeddings[source_rows],
        metric=str(metric),
    )
    transport = ot.emd(
        np.ones(target_rows.size) / target_rows.size,
        np.ones(source_rows.size) / source_rows.size,
        distance,
        numItermax=int(num_itermax),
    )
    matched_targets = target_rows[np.argmax(transport, axis=0)]
    return list(zip(source_rows.tolist(), matched_targets.tolist()))


class WeightedSGConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(int(in_channels), int(out_channels))

    def forward(self, hidden, edge_index, edge_weight):
        if edge_index.numel() == 0:
            return self.linear(hidden)
        edge_index = edge_index.to(device=hidden.device, dtype=torch.long)
        edge_weight = edge_weight.to(device=hidden.device, dtype=hidden.dtype)
        source, target = edge_index
        num_nodes = hidden.shape[0]
        self_loops = torch.arange(
            num_nodes,
            device=hidden.device,
            dtype=torch.long,
        )
        source = torch.cat((source, self_loops))
        target = torch.cat((target, self_loops))
        edge_weight = torch.cat((
            edge_weight,
            torch.ones(num_nodes, device=hidden.device, dtype=hidden.dtype),
        ))
        degree = torch.zeros(
            num_nodes,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        degree.scatter_add_(0, source, edge_weight)
        inverse_sqrt_degree = degree.clamp(min=1e-12).pow(-0.5)
        normalization = (
            inverse_sqrt_degree[source]
            * edge_weight
            * inverse_sqrt_degree[target]
        )
        propagated = torch.zeros_like(hidden)
        messages = hidden[target] * normalization.unsqueeze(-1)
        propagated.index_add_(0, source, messages.to(propagated.dtype))
        return self.linear(propagated)


class GraphConditionEncoder(nn.Module):
    def __init__(
        self,
        num_conditions,
        embedding_dim,
        edge_index,
        edge_weight,
        num_layers=3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(int(num_conditions), int(embedding_dim))
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList([
            WeightedSGConv(int(embedding_dim), int(embedding_dim))
            for _ in range(int(num_layers))
        ])
        self.norm = nn.LayerNorm(int(embedding_dim))
        self.register_buffer(
            "edge_index",
            torch.as_tensor(edge_index, dtype=torch.long),
        )
        self.register_buffer(
            "edge_weight",
            torch.as_tensor(edge_weight, dtype=torch.float32),
        )

    def forward(self, condition_ids):
        hidden = self.embedding.weight
        for index, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                self.edge_index,
                self.edge_weight.to(hidden.dtype),
            )
            if index < len(self.layers) - 1:
                hidden = torch.nn.functional.relu(hidden)
        return self.norm(hidden)[condition_ids]


class GeneticPerturbationCollator(CellCcreCollator):
    def __call__(self, records):
        batch = super().__call__(records)
        condition_ids = []
        condition_mask = []
        for record in records:
            use_condition = bool(record["use_condition"])
            condition_id = int(record["condition_id"])
            if use_condition and condition_id < 0:
                raise ValueError(
                    "conditioned records require a nonnegative condition ID"
                )
            condition_ids.append(max(condition_id, 0))
            condition_mask.append(use_condition)
        batch["condition_ids"] = torch.tensor(condition_ids, dtype=torch.long)
        batch["condition_mask"] = torch.tensor(condition_mask, dtype=torch.bool)
        return batch


class UniCellGeneticPerturbationModel(nn.Module):
    def __init__(
        self,
        encoder,
        mae_heads,
        condition_encoder,
        embedding_dim,
        num_outputs,
    ):
        super().__init__()
        self.encoder = encoder
        self.mae_heads = mae_heads
        self.condition_encoder = condition_encoder
        self.signal_decoder = nn.Linear(int(embedding_dim), int(num_outputs))

    def encode(self, batch):
        input_ids = batch["input_ids"]
        pair_ids = batch.get("cca_pair_ids")
        if pair_ids:
            repeated_ids = torch.cat(pair_ids).to(
                device=input_ids.device,
                dtype=torch.long,
                non_blocking=True,
            )
            token_embeddings, query_embeddings = self.encoder.embedder(
                input_ids,
                repeat_ids=repeated_ids,
            )
        else:
            repeated_ids = None
            token_embeddings = self.encoder.embedder(input_ids)
            query_embeddings = None

        condition_embeddings = self.condition_encoder(batch["condition_ids"])
        condition_mask = batch["condition_mask"].bool()
        first_embeddings = torch.where(
            condition_mask[:, None],
            condition_embeddings.to(token_embeddings.dtype),
            token_embeddings[:, 0],
        )
        token_embeddings = torch.cat(
            (first_embeddings[:, None], token_embeddings[:, 1:]),
            dim=1,
        )
        if self.encoder.token_injector is not None:
            if query_embeddings is None:
                token_embeddings = self.encoder.token_injector(
                    input_ids,
                    token_embeddings,
                )
            else:
                token_embeddings, query_embeddings = self.encoder.token_injector(
                    input_ids,
                    token_embeddings,
                    repeat_ids=repeated_ids,
                    repeat_embeddings=query_embeddings,
                )
        hidden = self.encoder.encoder(
            token_embeddings,
            key_padding_mask=batch["attention_mask"].bool(),
        )
        return hidden, query_embeddings

    def forward(self, batch):
        hidden, query_embeddings = self.encode(batch)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            signals = self.signal_decoder(hidden[:, 0].float())
        return {
            "hidden": hidden,
            "query_embeddings": query_embeddings,
            "signals": signals,
        }
