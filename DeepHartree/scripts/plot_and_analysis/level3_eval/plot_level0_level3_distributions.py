#!/usr/bin/env python3
"""Plot level-0 and level-3 density-error distributions in a 2 x 3 grid.

Rows correspond to PySCF grid levels 0 and 3. Columns correspond, in order,
to wNMAE, the weighted L1 norm, and the weighted L2 norm. Each panel overlays
the QM9 and VQM24 test-set distributions from the AD evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parents[1]
DEFAULT_INPUT_ROOT = SCRIPTS_DIR / "level3_eval"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR

FIGURE_WIDTH_MM = 183.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
FIGURE_HEIGHT_IN = 4.55
PUBLICATION_DPI = 600

DATASETS = ("qm9", "vqm24")
GRID_LEVELS = (0, 3)
METHOD = "ad"
COLORS = {"qm9": "#5F7F9F", "vqm24": "#B47E5F"}
DISPLAY_NAMES = {"qm9": "QM9", "vqm24": "VQM24"}


@dataclass(frozen=True)
class MetricSpec:
    column: str
    title: str
    xlabel: str
    scale: float = 1.0


METRICS = (
    MetricSpec("wnmae", "wNMAE", "wNMAE (%)", scale=100.0),
    MetricSpec("l1_integral_e", "L1 Norm", r"L1 norm ($e$)"),
    MetricSpec(
        "l2_integral_sqrt_e",
        "L2 Norm",
        r"L2 norm ($e$ Bohr$^{-3/2}$)",
    ),
)


@dataclass(frozen=True)
class EvaluationData:
    dataset: str
    grid_level: int
    method: str
    dataset_ids: tuple[str, ...]
    values: dict[str, np.ndarray]
    source: Path

    @property
    def n_molecules(self) -> int:
        return len(self.dataset_ids)


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#666666",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 7.0,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    return plt


def _single_value(rows: Sequence[dict[str, str]], column: str, path: Path) -> str:
    values = {row[column].strip() for row in rows}
    if len(values) != 1:
        raise ValueError(f"{path} contains multiple {column} values: {sorted(values)}")
    value = next(iter(values))
    if not value:
        raise ValueError(f"{path} contains an empty {column} value")
    return value


def load_evaluation(path: Path) -> EvaluationData:
    required = {"dataset_id", "dataset", "grid_level", "method"}
    required.update(spec.column for spec in METRICS)
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required.difference(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} contains no molecule rows")

    dataset_ids = tuple(row["dataset_id"].strip() for row in rows)
    if any(not item for item in dataset_ids):
        raise ValueError(f"{path} contains an empty dataset_id")
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError(f"{path} contains duplicate dataset_id values")

    values: dict[str, np.ndarray] = {}
    for spec in METRICS:
        try:
            array = np.asarray([float(row[spec.column]) for row in rows], dtype=float)
        except ValueError as exc:
            raise ValueError(f"{path}: {spec.column} contains a non-numeric value") from exc
        if np.any(~np.isfinite(array)) or np.any(array <= 0.0):
            raise ValueError(f"{path}: {spec.column} must be finite and positive")
        values[spec.column] = array

    return EvaluationData(
        dataset=_single_value(rows, "dataset", path),
        grid_level=int(_single_value(rows, "grid_level", path)),
        method=_single_value(rows, "method", path),
        dataset_ids=dataset_ids,
        values=values,
        source=path,
    )


def load_all(input_root: Path) -> dict[tuple[int, str], EvaluationData]:
    loaded: dict[tuple[int, str], EvaluationData] = {}
    for level in GRID_LEVELS:
        for dataset in DATASETS:
            path = input_root / f"{dataset}_grid{level}_{METHOD}" / "per_molecule_metrics.csv"
            if not path.is_file():
                raise FileNotFoundError(f"missing evaluation table: {path}")
            data = load_evaluation(path)
            expected = (dataset, level, METHOD)
            observed = (data.dataset, data.grid_level, data.method)
            if observed != expected:
                raise ValueError(f"{path}: expected metadata {expected}, found {observed}")
            loaded[(level, dataset)] = data

    for dataset in DATASETS:
        level0_ids = set(loaded[(0, dataset)].dataset_ids)
        level3_ids = set(loaded[(3, dataset)].dataset_ids)
        if level0_ids != level3_ids:
            only0 = len(level0_ids - level3_ids)
            only3 = len(level3_ids - level0_ids)
            raise ValueError(
                f"{dataset}: level-0 and level-3 molecule sets differ "
                f"({only0} only at level 0; {only3} only at level 3)"
            )
    return loaded


def log_histogram_edges(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Choose common log-spaced bins for all distributions in one panel."""
    combined = np.concatenate(arrays)
    log_values = np.log10(combined)
    q25, q75 = np.quantile(log_values, (0.25, 0.75))
    width = 2.0 * (q75 - q25) / np.cbrt(log_values.size)
    if not math.isfinite(width) or width <= np.finfo(float).eps:
        n_bins = 40
    else:
        n_bins = int(np.ceil(np.ptp(log_values) / width))
    n_bins = int(np.clip(n_bins, 30, 60))
    return np.logspace(float(log_values.min()), float(log_values.max()), n_bins + 1)


def configure_log_ticks(ax, lower: float, upper: float) -> None:
    """Use readable ticks without Matplotlib's crowded minor-tick labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    log_span = math.log10(upper) - math.log10(lower)
    subdivisions = (1.0, 2.0, 5.0) if log_span <= 1.5 else (1.0,)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subdivisions))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())

    def formatter(value: float, _position: int) -> str:
        if value <= 0.0:
            return ""
        if value >= 1.0:
            return f"{value:g}"
        return f"{value:.3g}"

    ax.xaxis.set_major_formatter(FuncFormatter(formatter))


def draw_distribution(ax, datasets: Sequence[EvaluationData], spec: MetricSpec) -> None:
    displayed = [data.values[spec.column] * spec.scale for data in datasets]
    bins = log_histogram_edges(displayed)
    for data, values in zip(datasets, displayed):
        weights = np.full(values.size, 100.0 / values.size)
        counts, _ = np.histogram(values, bins=bins, weights=weights)
        color = COLORS[data.dataset]
        ax.stairs(counts, bins, color=color, fill=True, alpha=0.16, lw=0, zorder=1)
        ax.stairs(counts, bins, color=color, lw=1.0, zorder=3)
        ax.axvline(
            float(np.median(values)),
            color=color,
            lw=0.8,
            ls=(0, (3.0, 2.2)),
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_xlim(bins[0] / 1.08, bins[-1] * 1.08)
    configure_log_ticks(ax, bins[0] / 1.08, bins[-1] * 1.08)
    ax.set_xlabel(spec.xlabel)
    ax.set_title(spec.title, pad=4)
    ax.margins(y=0.06)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.15,
        1.03,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        clip_on=False,
    )


def write_summary(
    data: dict[tuple[int, str], EvaluationData], output_dir: Path
) -> Path:
    path = output_dir / "level0_level3_distribution_summary.csv"
    fieldnames = (
        "grid_level",
        "dataset",
        "metric",
        "unit",
        "n_molecules",
        "mean",
        "median",
        "p95",
        "maximum",
    )
    units = {
        "wnmae": "%",
        "l1_integral_e": "e",
        "l2_integral_sqrt_e": "e Bohr^-3/2",
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for level in GRID_LEVELS:
            for dataset in DATASETS:
                item = data[(level, dataset)]
                for spec in METRICS:
                    values = item.values[spec.column] * spec.scale
                    writer.writerow(
                        {
                            "grid_level": level,
                            "dataset": dataset,
                            "metric": spec.title,
                            "unit": units[spec.column],
                            "n_molecules": item.n_molecules,
                            "mean": f"{np.mean(values):.12g}",
                            "median": f"{np.median(values):.12g}",
                            "p95": f"{np.quantile(values, 0.95):.12g}",
                            "maximum": f"{np.max(values):.12g}",
                        }
                    )
    return path


def write_manifest(
    data: dict[tuple[int, str], EvaluationData], output_dir: Path
) -> Path:
    manifest = {
        "figure": "level0_level3_distributions.[pdf|png|svg|tiff]",
        "layout": {
            "rows": {"top": "PySCF grid level 0", "bottom": "PySCF grid level 3"},
            "columns": [spec.title for spec in METRICS],
        },
        "metrics": {
            "wNMAE": "100 * integral(|rho_pred-rho_ref|) / integral(|rho_ref|)",
            "L1 Norm": "integral(|rho_pred-rho_ref|), in electrons",
            "L2 Norm": "sqrt(integral((rho_pred-rho_ref)^2)), in e Bohr^-3/2",
        },
        "distributions": {
            "unit_of_analysis": "molecule",
            "normalization": "percentage of molecules per bin within each dataset",
            "binning": "common log-spaced bins for QM9 and VQM24 within each panel",
            "vertical_lines": "dataset median",
        },
        "inputs": [
            {
                "grid_level": level,
                "dataset": dataset,
                "method": METHOD,
                "n_molecules": data[(level, dataset)].n_molecules,
                "path": str(data[(level, dataset)].source),
            }
            for level in GRID_LEVELS
            for dataset in DATASETS
        ],
    }
    path = output_dir / "level0_level3_distributions_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def plot_figure(
    data: dict[tuple[int, str], EvaluationData],
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    from matplotlib.lines import Line2D

    plt = configure_matplotlib()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        sharey="row",
        layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.08, w_pad=0.05, hspace=0.10, wspace=0.08)

    panel_index = 0
    for row, level in enumerate(GRID_LEVELS):
        panel_data = [data[(level, dataset)] for dataset in DATASETS]
        for column, spec in enumerate(METRICS):
            ax = axes[row, column]
            draw_distribution(ax, panel_data, spec)
            add_panel_label(ax, chr(ord("a") + panel_index))
            panel_index += 1
            if column == 0:
                ax.set_ylabel("Molecules per bin (%)")
                ax.text(
                    0.97,
                    0.95,
                    f"Grid level {level}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.0,
                    fontweight="bold",
                )

    legend_handles = [
        Line2D([], [], color=COLORS[name], lw=1.5, label=DISPLAY_NAMES[name])
        for name in DATASETS
    ]
    legend_handles.append(
        Line2D([], [], color="#666666", lw=0.8, ls=(0, (3.0, 2.2)), label="Median")
    )
    axes[0, 2].legend(
        handles=legend_handles,
        loc="upper right",
        handlelength=1.8,
        borderaxespad=0.3,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for output_format in formats:
        path = output_dir / f"level0_level3_distributions.{output_format}"
        kwargs: dict[str, object] = {"format": output_format}
        if output_format in {"png", "tiff"}:
            kwargs["dpi"] = dpi if output_format == "tiff" else min(dpi, 300)
        if output_format == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def parse_formats(value: str) -> tuple[str, ...]:
    allowed = {"pdf", "png", "svg", "tiff"}
    formats: list[str] = []
    for raw in value.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        if item not in allowed:
            raise argparse.ArgumentTypeError(
                f"unsupported format {item!r}; choose from {','.join(sorted(allowed))}"
            )
        if item not in formats:
            formats.append(item)
    if not formats:
        raise argparse.ArgumentTypeError("at least one output format is required")
    return tuple(formats)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help=f"directory containing the four evaluation directories (default: {DEFAULT_INPUT_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--formats",
        type=parse_formats,
        default=parse_formats("pdf,png,svg,tiff"),
        help="comma-separated export formats (default: pdf,png,svg,tiff)",
    )
    parser.add_argument("--dpi", type=int, default=PUBLICATION_DPI)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")
    data = load_all(args.input_root.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = plot_figure(data, output_dir, args.formats, args.dpi)
    summary_path = write_summary(data, output_dir)
    manifest_path = write_manifest(data, output_dir)
    for path in (*figure_paths, summary_path, manifest_path):
        print(path)


if __name__ == "__main__":
    main()
