#!/usr/bin/env python3
"""Plot the Hybrid7 finite-difference step-size scan.

The 1 x 3 publication figure shows mean wNMAE, L1, and L2 across the tested
step sizes. Shaded bands are paired-molecule bootstrap 95% confidence
intervals for the mean. The step selected by the wNMAE criterion is marked in
all panels.

Example
-------
python DeepHartree/scripts/plot_and_analysis/hybrid7_test/plot_hybrid7_step_scan.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


FIGURE_WIDTH_MM = 183.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
FIGURE_HEIGHT_IN = 2.42
PUBLICATION_DPI = 600
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20260923

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parents[1] / "hybrid7_test" / "results"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    color: str
    scale: float = 1.0


# Muted, color-vision-accessible hues that are distinct from the properties
# figure palette while retaining its restrained publication aesthetic.
METRICS = (
    MetricSpec("wnmae", "wNMAE", "#008A8A", 1_000.0),
    MetricSpec("l1", r"$L_1$", "#C45A22"),
    MetricSpec("l2", r"$L_2$", "#7259A6"),
)


@dataclass(frozen=True)
class ScanData:
    steps: np.ndarray
    molecule_ids: tuple[str, ...]
    values: dict[str, np.ndarray]


@dataclass(frozen=True)
class MetricSummary:
    spec: MetricSpec
    mean: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray


def apply_figure_style() -> None:
    """Apply compact Nature-style typography and axes."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.4,
            "axes.titleweight": "normal",
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#4D4D4D",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": PUBLICATION_DPI,
            "axes.unicode_minus": True,
        }
    )


def read_scan_data(path: Path) -> ScanData:
    """Read the long-form molecule-by-step metric table into aligned matrices."""
    required = {"dataset_id", "step_bohr", *(spec.key for spec in METRICS)}
    records: dict[tuple[str, float], dict[str, float]] = {}
    molecule_ids: set[str] = set()
    steps: set[float] = set()

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            molecule_id = str(row["dataset_id"]).strip()
            if not molecule_id:
                raise ValueError(f"Empty dataset_id at {path}:{line_number}")
            try:
                step = float(row["step_bohr"])
                metric_values = {spec.key: float(row[spec.key]) for spec in METRICS}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value at {path}:{line_number}") from exc
            if step <= 0 or not math.isfinite(step):
                raise ValueError(f"step_bohr must be finite and positive at line {line_number}")
            if not all(math.isfinite(value) and value >= 0 for value in metric_values.values()):
                raise ValueError(f"Metrics must be finite and non-negative at line {line_number}")
            key = (molecule_id, step)
            if key in records:
                raise ValueError(f"Duplicate molecule/step pair at {path}:{line_number}")
            records[key] = metric_values
            molecule_ids.add(molecule_id)
            steps.add(step)

    ordered_ids = tuple(sorted(molecule_ids))
    ordered_steps = np.asarray(sorted(steps), dtype=float)
    if len(ordered_ids) < 2 or len(ordered_steps) < 2:
        raise ValueError("The scan requires at least two molecules and two step sizes")

    expected = {(molecule_id, float(step)) for molecule_id in ordered_ids for step in ordered_steps}
    missing_pairs = expected.difference(records)
    extra_pairs = set(records).difference(expected)
    if missing_pairs or extra_pairs:
        raise ValueError(
            "The molecule-by-step table is incomplete: "
            f"missing={len(missing_pairs)}, extra={len(extra_pairs)}"
        )

    values: dict[str, np.ndarray] = {}
    for spec in METRICS:
        values[spec.key] = np.asarray(
            [
                [records[(molecule_id, float(step))][spec.key] for molecule_id in ordered_ids]
                for step in ordered_steps
            ],
            dtype=float,
        )
    return ScanData(ordered_steps, ordered_ids, values)


def read_recommended_step(path: Path, data: ScanData) -> tuple[float, str]:
    """Read the selected step or derive it from minimum mean wNMAE."""
    fallback_index = int(np.argmin(data.values["wnmae"].mean(axis=1)))
    fallback = float(data.steps[fallback_index])
    if not path.is_file():
        return fallback, "minimum mean wNMAE"

    payload = json.loads(path.read_text(encoding="utf-8"))
    step = float(payload.get("recommended_step_bohr", fallback))
    if not np.any(np.isclose(data.steps, step, rtol=0.0, atol=1e-12)):
        raise ValueError(f"Recommended step {step:g} is absent from the scan")
    criterion = str(payload.get("selection_criterion", "minimum mean wNMAE"))
    return step, criterion


def validate_step_summary(path: Path, data: ScanData) -> None:
    """Cross-check supplied aggregate means against the molecule-level table."""
    if not path.is_file():
        return
    expected = {
        float(step): {
            "molecules": len(data.molecule_ids),
            **{
                f"mean_{spec.key}": float(data.values[spec.key][index].mean())
                for spec in METRICS
            },
        }
        for index, step in enumerate(data.steps)
    }
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(data.steps):
        raise ValueError("step_summary.csv and molecule-level data have different step counts")
    for row in rows:
        step = float(row["step_bohr"])
        if step not in expected:
            raise ValueError(f"Unexpected step {step:g} in {path}")
        if int(row["molecules"]) != expected[step]["molecules"]:
            raise ValueError(f"Molecule count mismatch for step {step:g}")
        for spec in METRICS:
            key = f"mean_{spec.key}"
            if not math.isclose(float(row[key]), expected[step][key], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Mean {spec.key} mismatch for step {step:g}")


def summarize_scan(
    data: ScanData,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[MetricSummary]:
    """Compute means and paired-molecule percentile bootstrap intervals."""
    rng = np.random.default_rng(bootstrap_seed)
    molecule_count = len(data.molecule_ids)
    resample_indices = rng.integers(
        0,
        molecule_count,
        size=(bootstrap_samples, molecule_count),
    )
    summaries: list[MetricSummary] = []
    for spec in METRICS:
        matrix = data.values[spec.key]
        boot_means = matrix[:, resample_indices].mean(axis=2)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5], axis=1)
        summaries.append(
            MetricSummary(
                spec=spec,
                mean=matrix.mean(axis=1),
                ci_low=np.asarray(ci_low),
                ci_high=np.asarray(ci_high),
            )
        )
    return summaries


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        clip_on=False,
    )


def padded_limits(low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    minimum = float(np.min(low))
    maximum = float(np.max(high))
    span = maximum - minimum
    if span <= np.finfo(float).eps:
        span = max(abs(maximum), 1.0) * 0.1
    return max(0.0, minimum - 0.10 * span), maximum + 0.16 * span


def draw_panel(
    ax: plt.Axes,
    steps: np.ndarray,
    summary: MetricSummary,
    selected_step: float,
    panel_index: int,
) -> None:
    spec = summary.spec
    scale = spec.scale
    mean = summary.mean * scale
    ci_low = summary.ci_low * scale
    ci_high = summary.ci_high * scale

    ax.fill_between(
        steps,
        ci_low,
        ci_high,
        color=spec.color,
        alpha=0.16,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        steps,
        mean,
        color=spec.color,
        lw=1.45,
        marker="o",
        ms=3.7,
        markerfacecolor="white",
        markeredgecolor=spec.color,
        markeredgewidth=0.85,
        zorder=3,
    )
    selected_index = int(np.flatnonzero(np.isclose(steps, selected_step, atol=1e-12))[0])
    ax.axvline(
        selected_step,
        color="#5A5A5A",
        lw=0.75,
        ls=(0, (2.2, 2.0)),
        zorder=0,
    )
    ax.scatter(
        [selected_step],
        [mean[selected_index]],
        s=30,
        facecolor=spec.color,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

    ax.set_xlim(float(steps.min()) - 0.004, float(steps.max()) + 0.004)
    ax.set_ylim(*padded_limits(ci_low, ci_high))
    ax.set_xticks([0.01, 0.03, 0.05, 0.07, 0.09])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("Step size (bohr)")
    ax.set_title(spec.label, pad=4.0)
    ax.tick_params(axis="both", which="major", pad=2.0)
    add_panel_label(ax, chr(ord("a") + panel_index))

    if spec.key == "wnmae":
        ax.set_ylabel(r"wNMAE ($\times 10^{-3}$)")
        ax.text(
            0.97,
            0.94,
            f"Selected: {selected_step:.2f} bohr",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=5.8,
            color="#4D4D4D",
        )
    else:
        ax.set_ylabel(spec.label)


def plot_figure(
    data: ScanData,
    summaries: Sequence[MetricSummary],
    selected_step: float,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        gridspec_kw={
            "left": 0.075,
            "right": 0.985,
            "bottom": 0.265,
            "top": 0.86,
            "wspace": 0.42,
        },
    )
    for index, (ax, summary) in enumerate(zip(axes, summaries)):
        draw_panel(ax, data.steps, summary, selected_step, index)

    fig.text(
        0.075,
        0.055,
        f"Mean and paired-molecule bootstrap 95% CI; n = {len(data.molecule_ids)} molecules.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#4D4D4D",
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        path = output_stem.with_suffix(f".{fmt}")
        kwargs: dict[str, Any] = {
            "format": fmt,
            "bbox_inches": "tight",
            "pad_inches": 0.025,
        }
        if fmt in {"png", "tiff"}:
            kwargs["dpi"] = dpi
        if fmt == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def write_source_data(
    path: Path,
    data: ScanData,
    summaries: Sequence[MetricSummary],
    selected_step: float,
) -> None:
    fields = (
        "step_bohr",
        "metric",
        "n_molecules",
        "mean",
        "ci95_low",
        "ci95_high",
        "selected_step",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            for index, step in enumerate(data.steps):
                writer.writerow(
                    {
                        "step_bohr": float(step),
                        "metric": summary.spec.key,
                        "n_molecules": len(data.molecule_ids),
                        "mean": float(summary.mean[index]),
                        "ci95_low": float(summary.ci_low[index]),
                        "ci95_high": float(summary.ci_high[index]),
                        "selected_step": bool(math.isclose(float(step), selected_step)),
                    }
                )


def write_summary(
    path: Path,
    data: ScanData,
    summaries: Sequence[MetricSummary],
    selected_step: float,
    criterion: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> None:
    payload = {
        "molecules": len(data.molecule_ids),
        "steps_bohr": [float(step) for step in data.steps],
        "selected_step_bohr": selected_step,
        "selection_criterion": criterion,
        "center": "arithmetic mean across molecules",
        "interval": "paired-molecule percentile bootstrap 95% confidence interval",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "metrics": {
            summary.spec.key: {
                "color": summary.spec.color,
                "mean": [float(value) for value in summary.mean],
                "ci95_low": [float(value) for value in summary.ci_low],
                "ci95_high": [float(value) for value in summary.ci_high],
            }
            for summary in summaries
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_formats(value: str) -> tuple[str, ...]:
    supported = {"svg", "pdf", "png", "tiff"}
    formats: list[str] = []
    for item in value.split(","):
        fmt = item.strip().lower()
        if fmt == "tif":
            fmt = "tiff"
        if not fmt:
            continue
        if fmt not in supported:
            raise argparse.ArgumentTypeError(
                f"Unsupported format {fmt!r}; choose from {sorted(supported)}"
            )
        if fmt not in formats:
            formats.append(fmt)
    if not formats:
        raise argparse.ArgumentTypeError("At least one output format is required")
    return tuple(formats)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing per_molecule_step_metrics.csv and metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the figure and its source-data files.",
    )
    parser.add_argument(
        "--formats",
        type=parse_formats,
        default=parse_formats("svg,pdf,png,tiff"),
        help="Comma-separated formats (default: svg,pdf,png,tiff).",
    )
    parser.add_argument("--dpi", type=int, default=PUBLICATION_DPI)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.dpi < 300:
        parser.error("--dpi must be at least 300 for publication output")
    if args.bootstrap_samples < 1_000:
        parser.error("--bootstrap-samples must be at least 1000")

    metrics_path = args.results_dir / "per_molecule_step_metrics.csv"
    if not metrics_path.is_file():
        parser.error(f"input file does not exist: {metrics_path}")

    apply_figure_style()
    data = read_scan_data(metrics_path)
    validate_step_summary(args.results_dir / "step_summary.csv", data)
    selected_step, criterion = read_recommended_step(
        args.results_dir / "recommendation.json", data
    )
    summaries = summarize_scan(data, args.bootstrap_samples, args.bootstrap_seed)

    output_stem = args.output_dir / "hybrid7_step_scan"
    saved = plot_figure(
        data,
        summaries,
        selected_step,
        output_stem,
        args.formats,
        args.dpi,
    )
    source_path = args.output_dir / "hybrid7_step_scan_source_data.csv"
    summary_path = args.output_dir / "hybrid7_step_scan_summary.json"
    write_source_data(source_path, data, summaries, selected_step)
    write_summary(
        summary_path,
        data,
        summaries,
        selected_step,
        criterion,
        args.bootstrap_samples,
        args.bootstrap_seed,
    )

    print(
        f"Analyzed {len(data.molecule_ids)} molecules at {len(data.steps)} step sizes; "
        f"selected {selected_step:.2f} bohr."
    )
    for path in saved:
        print(f"Wrote {path}")
    print(f"Wrote {source_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
