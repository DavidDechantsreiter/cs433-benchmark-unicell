from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PLOT_DIR = Path(__file__).resolve().parent
BASELINE_DIR = PLOT_DIR / "baseline_numbers"
FIGURE_DIR = PLOT_DIR / "figures"

METHOD_COLORS = {
    "borzoi": "#C17C4A",
    "ATAC-GFM": "#C17C4A",
    "Borzoi (ours)": "#5B7395",
    "chromfound": "#E76F51",
    "ChromFound": "#E76F51",
    "epiagent": "#5AA469",
    "Epiagent": "#5AA469",
    "EpiAgent": "#B36A4B",
    "peakvi": "#66C2A5",
    "pca": "#8C564B",
    "PCA": "#8C564B",
    "atacformer": "#BC80BD",
    "epifoundation": "#6B7FD7",
    "pca_mlp": "#9467BD",
    "cellcano_ours": "#E377C2",
    "random": "#4C72B0",
    "Raw": "#9E9E9E",
    "Perturbed mean": "#7A7A7A",
    "unicell": "#D81B60",
    "unicell_scratch": "#F08AB0",
    "UniCell": "#D81B60",
    "UniCell (ours)": "#D81B60",
    "UniCell (scratch)": "#F08AB0",
    "scbasset": "#17BECF"
}


def apply_plot_style() -> None:
    plt.style.use("default")
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ordered_values(values, preferred: list[str]) -> list[str]:
    present = list(dict.fromkeys(str(value) for value in values))
    return [value for value in preferred if value in present] + [
        value for value in present if value not in preferred
    ]


def method_palette(methods: list[str]) -> dict[str, str]:
    fallback = plt.get_cmap("tab20")
    return {
        method: METHOD_COLORS.get(method, fallback(index % 20))
        for index, method in enumerate(methods)
    }


def load_plot_metrics(
    baseline_path: Path,
    eval_cache_dir: Path | None,
    task_dir: str,
    expected_columns: set[str],
    evaluation_model: str | None = None,
    dataset_subdirectories: bool = False,
    default_dataset: str | None = None,
) -> pd.DataFrame:
    baseline = pd.read_csv(baseline_path)
    if default_dataset is not None and "dataset" not in baseline.columns:
        baseline["dataset"] = default_dataset
    missing = expected_columns - set(baseline.columns)
    if missing:
        raise ValueError(
            f"{baseline_path} is missing columns: {sorted(missing)}"
        )
    baseline["_metric_source"] = "baseline"
    if eval_cache_dir is None:
        return baseline

    if dataset_subdirectories:
        task_root = (
            eval_cache_dir
            if eval_cache_dir.name == task_dir
            else eval_cache_dir / task_dir
        )
        eval_paths = sorted(task_root.glob("*/plot_metrics.csv"))
        if not eval_paths:
            raise FileNotFoundError(
                f"dataset plot_metrics.csv files not found under {task_root}"
            )
    else:
        candidates = [
            eval_cache_dir / "plot_metrics.csv",
            eval_cache_dir / task_dir / "plot_metrics.csv",
        ]
        eval_path = next((path for path in candidates if path.is_file()), None)
        if eval_path is None:
            searched = ", ".join(str(path) for path in candidates)
            raise FileNotFoundError(
                f"plot_metrics.csv not found; searched: {searched}"
            )
        eval_paths = [eval_path]

    evaluation_frames = []
    for eval_path in eval_paths:
        evaluation = pd.read_csv(eval_path)
        if default_dataset is not None and "dataset" not in evaluation.columns:
            evaluation["dataset"] = default_dataset
        missing = expected_columns - set(evaluation.columns)
        if missing:
            raise ValueError(
                f"{eval_path} is missing columns: {sorted(missing)}"
            )
        evaluation_frames.append(evaluation)
        print(f"Loaded evaluation metrics from {eval_path}")
    evaluation = pd.concat(evaluation_frames, ignore_index=True)
    evaluation["_metric_source"] = "evaluation"
    if evaluation_model is not None:
        evaluation = evaluation.copy()
        evaluation["model"] = evaluation_model
    return pd.concat(
        [baseline, evaluation],
        ignore_index=True,
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def save_figure(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
