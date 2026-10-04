#!/usr/bin/env python3
"""Analyze and plot the AD model's OE62 size-OOD results.

The input is the JSONL file produced by ``scripts/OOD/evaluate.py``. Each
successful record contains both the AD prediction and an embedded reference
dictionary. The figure follows the repository's earlier OE62 OOD figure: a
size-dependent total-energy error panel is supported by an identity plot, an
empirical cumulative distribution, and component-wise errors.

The figure supports a deliberately narrow conclusion: total energy remains
accurate per atom beyond the QM9 training-size limit. Component errors are
shown separately because a small total-energy residual can result from error
cancellation and does not establish component-wise accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


HARTREE_TO_EV = 27.211386245988
FIG_WIDTH_IN = 183.0 / 25.4
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = SCRIPT_DIR.parents[1] / "OOD" / "results" / "ad" / "properties.jsonl"
DEFAULT_OUTPUT_STEM = SCRIPT_DIR / "oe62_ad_ood_generalization"

PALETTE = {
    "hero": "#0F4D92",
    "accent": "#B64342",
    "context": "#A8A8A8",
    "neutral_mid": "#767676",
    "neutral_dark": "#272727",
}

COMPONENTS = (
    ("energy", r"$E_{\mathrm{tot}}$"),
    ("E_xc", r"$E_{\mathrm{xc}}$"),
    ("E_kin", r"$E_{\mathrm{kin}}$"),
    ("E_J", r"$E_J$"),
    ("E_ne", r"$E_{\mathrm{ne}}$"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help="AD OOD properties JSONL containing embedded reference values.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=DEFAULT_OUTPUT_STEM,
        help="Output path without an extension.",
    )
    parser.add_argument(
        "--max-qm9-atoms",
        type=int,
        default=29,
        help="Largest molecular size represented in QM9 (default: 29).",
    )
    parser.add_argument(
        "--size-bin-width",
        type=int,
        default=5,
        help="Atom-count bin width for the robust size trend (default: 5).",
    )
    args = parser.parse_args()
    if args.max_qm9_atoms < 1:
        parser.error("--max-qm9-atoms must be positive")
    if args.size_bin_width < 1:
        parser.error("--size-bin-width must be positive")
    return args


def apply_figure_style() -> None:
    """Apply the repository's compact, publication-oriented OOD style."""
    mpl.rcParams.update(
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
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#666666",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.fontsize": 7.4,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
        }
    )


def read_latest_successful_records(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Return the latest successful row per dataset ID and audit metadata."""
    records: dict[str, dict[str, Any]] = {}
    statuses: Counter[str] = Counter()
    successful_rows = 0
    total_rows = 0

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from error
            status = str(row.get("status", "missing"))
            statuses[status] += 1
            if status != "ok":
                continue
            dataset_id = row.get("dataset_id")
            if not isinstance(dataset_id, str) or not dataset_id:
                raise ValueError(
                    f"Successful row at line {line_number} has no dataset_id"
                )
            successful_rows += 1
            records[dataset_id] = row

    if not records:
        raise ValueError(f"No successful records found in {path}")

    metadata = {
        "input_records": total_rows,
        "status_counts": dict(sorted(statuses.items())),
        "successful_records": successful_rows,
        "unique_successful_records": len(records),
        "duplicate_successful_records": successful_rows - len(records),
    }
    return records, metadata


def build_analysis_rows(
    records: dict[str, dict[str, Any]], max_qm9_atoms: int
) -> list[dict[str, float | int | str]]:
    """Validate and flatten predictions and their embedded references."""
    rows: list[dict[str, float | int | str]] = []
    component_keys = tuple(key for key, _label in COMPONENTS)

    for dataset_id in sorted(records):
        record = records[dataset_id]
        reference = record.get("reference")
        if not isinstance(reference, dict):
            raise ValueError(f"{dataset_id} has no embedded reference dictionary")
        try:
            natm = int(record["natm"])
            values = {f"model_{key}": float(record[key]) for key in component_keys}
            values.update(
                {f"reference_{key}": float(reference[key]) for key in component_keys}
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{dataset_id} has incomplete or non-numeric energy data"
            ) from error
        if natm <= max_qm9_atoms:
            raise ValueError(
                f"{dataset_id} is not size-OOD: natm={natm}, "
                f"QM9 limit={max_qm9_atoms}"
            )
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"{dataset_id} contains a non-finite energy value")
        rows.append({"dataset_id": dataset_id, "natm": natm, **values})

    return rows


def quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="linear"))


def calculate_statistics(
    rows: list[dict[str, float | int | str]], audit: dict[str, Any], max_qm9_atoms: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    natm = np.asarray([row["natm"] for row in rows], dtype=np.float64)
    reference_energy = np.asarray(
        [row["reference_energy"] for row in rows], dtype=np.float64
    )
    model_energy = np.asarray(
        [row["model_energy"] for row in rows], dtype=np.float64
    )
    reference_energy_ev_atom = reference_energy / natm * HARTREE_TO_EV
    model_energy_ev_atom = model_energy / natm * HARTREE_TO_EV
    signed_error_mev_atom = (
        model_energy_ev_atom - reference_energy_ev_atom
    ) * 1_000.0
    absolute_error_mev_atom = np.abs(signed_error_mev_atom)

    residual = model_energy_ev_atom - reference_energy_ev_atom
    total_sum_squares = float(
        np.sum((reference_energy_ev_atom - reference_energy_ev_atom.mean()) ** 2)
    )
    r_squared = 1.0 - float(np.sum(residual**2)) / total_sum_squares

    component_mae: dict[str, float] = {}
    for key, _label in COMPONENTS:
        reference = np.asarray(
            [row[f"reference_{key}"] for row in rows], dtype=np.float64
        )
        model = np.asarray(
            [row[f"model_{key}"] for row in rows], dtype=np.float64
        )
        component_mae[key] = float(
            np.mean(np.abs(model - reference) / natm * HARTREE_TO_EV)
        )

    summary = {
        **audit,
        "analyzed_records": len(rows),
        "method": "ad",
        "reference_source": "embedded reference values in each result record",
        "ood_definition": f"molecules with more than {max_qm9_atoms} atoms",
        "natm_min": int(natm.min()),
        "natm_max": int(natm.max()),
        "total_energy_mae_mev_per_atom": float(absolute_error_mev_atom.mean()),
        "total_energy_median_absolute_error_mev_per_atom": quantile(
            absolute_error_mev_atom, 0.50
        ),
        "total_energy_p90_absolute_error_mev_per_atom": quantile(
            absolute_error_mev_atom, 0.90
        ),
        "total_energy_max_absolute_error_mev_per_atom": float(
            absolute_error_mev_atom.max()
        ),
        "total_energy_mean_signed_error_mev_per_atom": float(
            signed_error_mev_atom.mean()
        ),
        "total_energy_per_atom_r2": r_squared,
        "component_mae_ev_per_atom": component_mae,
    }
    arrays = {
        "natm": natm,
        "reference_energy_ev_atom": reference_energy_ev_atom,
        "model_energy_ev_atom": model_energy_ev_atom,
        "absolute_error_mev_atom": absolute_error_mev_atom,
    }
    return summary, arrays


def add_panel_label(ax: plt.Axes, label: str, *, x: float = -0.13) -> None:
    ax.text(
        x,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        clip_on=False,
    )


def plot_size_error(
    ax: plt.Axes,
    natm: np.ndarray,
    total_error_mev: np.ndarray,
    max_qm9_atoms: int,
    bin_width: int,
) -> None:
    ax.scatter(
        natm,
        total_error_mev,
        s=7,
        color=PALETTE["context"],
        alpha=0.30,
        linewidths=0,
        label="Individual molecule",
    )
    start = int(natm.min()) // bin_width * bin_width
    edges = np.arange(start, int(natm.max()) + 2 * bin_width, bin_width)
    centers: list[float] = []
    medians: list[float] = []
    low: list[float] = []
    high: list[float] = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        values = total_error_mev[(natm >= lower) & (natm < upper)]
        if len(values) == 0:
            continue
        centers.append((lower + upper - 1) / 2)
        medians.append(quantile(values, 0.50))
        low.append(quantile(values, 0.10))
        high.append(quantile(values, 0.90))

    ax.fill_between(
        centers,
        low,
        high,
        color=PALETTE["hero"],
        alpha=0.15,
        linewidth=0,
        label="10–90% within size bin",
    )
    ax.plot(
        centers,
        medians,
        color=PALETTE["hero"],
        marker="o",
        markersize=3,
        linewidth=1.3,
        label="Median within size bin",
    )
    ax.axvspan(
        max_qm9_atoms - 0.5,
        max_qm9_atoms + 0.5,
        color=PALETTE["neutral_mid"],
        alpha=0.16,
        zorder=0,
    )
    ax.set_yscale("log")
    ax.set_xlim(max_qm9_atoms - 0.7, natm.max() + 1.5)
    ax.set_xlabel("Atoms per molecule")
    ax.set_ylabel(r"$|\Delta E_{\mathrm{tot}}|$ (meV atom$^{-1}$)")
    ax.set_title("Size-OOD total-energy error", pad=5, loc="center")
    ax.text(
        0.02,
        0.93,
        f"QM9: ≤{max_qm9_atoms} atoms",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=PALETTE["neutral_mid"],
        fontsize=6,
    )
    ax.legend(loc="upper right", handlelength=2.0)


def plot_identity(
    ax: plt.Axes,
    reference_energy_ev_atom: np.ndarray,
    model_energy_ev_atom: np.ndarray,
    r_squared: float,
    mae_mev: float,
) -> None:
    lower = min(reference_energy_ev_atom.min(), model_energy_ev_atom.min())
    upper = max(reference_energy_ev_atom.max(), model_energy_ev_atom.max())
    pad = 0.025 * (upper - lower)
    ax.scatter(
        reference_energy_ev_atom,
        model_energy_ev_atom,
        s=7,
        color=PALETTE["hero"],
        alpha=0.38,
        linewidths=0,
    )
    ax.plot(
        [lower - pad, upper + pad],
        [lower - pad, upper + pad],
        color=PALETTE["neutral_mid"],
        linewidth=0.8,
        linestyle="--",
    )
    ax.set_xlim(lower - pad, upper + pad)
    ax.set_ylim(lower - pad, upper + pad)
    ax.set_xlabel(r"Reference $E_{\mathrm{tot}}$ (eV atom$^{-1}$)")
    ax.set_ylabel(r"AD model $E_{\mathrm{tot}}$ (eV atom$^{-1}$)")
    ax.text(
        0.04,
        0.95,
        f"$R^2$ = {r_squared:.2f}\nMAE = {mae_mev:.1f} meV atom$^{{-1}}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
    )


def plot_cdf(
    ax: plt.Axes, total_error_mev: np.ndarray, median_mev: float, p90_mev: float
) -> None:
    errors = np.sort(total_error_mev)
    percentile = np.arange(1, len(errors) + 1) / len(errors) * 100.0
    ax.plot(errors, percentile, color=PALETTE["hero"], linewidth=1.4)
    ax.axvline(
        median_mev,
        color=PALETTE["neutral_mid"],
        linewidth=0.7,
        linestyle="--",
    )
    ax.axvline(
        p90_mev,
        color=PALETTE["accent"],
        linewidth=0.8,
        linestyle="--",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"$|\Delta E_{\mathrm{tot}}|$ (meV atom$^{-1}$)")
    ax.set_ylabel("Molecules at or below error (%)")
    ax.set_ylim(0, 100)
    ax.text(
        0.04,
        0.08,
        f"median {median_mev:.1f}\n90% {p90_mev:.1f}",
        transform=ax.transAxes,
        color=PALETTE["neutral_mid"],
        fontsize=6.5,
    )


def plot_component_mae(
    ax: plt.Axes, component_mae_ev_atom: dict[str, float]
) -> None:
    labels = [label for key, label in COMPONENTS]
    values = [component_mae_ev_atom[key] for key, _label in COMPONENTS]
    y_positions = np.arange(len(labels))[::-1]
    floor = min(values) / 3.0
    for index, (y_position, value) in enumerate(zip(y_positions, values)):
        color = PALETTE["hero"] if index == 0 else PALETTE["neutral_mid"]
        ax.hlines(y_position, floor, value, color=color, linewidth=1.1)
        ax.plot(value, y_position, marker="o", color=color, markersize=4.0)
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.8, max(values) * 1.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"MAE (eV atom$^{-1}$)")


def export_source_data(
    rows: list[dict[str, float | int | str]], path: Path
) -> None:
    fieldnames = ["dataset_id", "natm"]
    for key, _label in COMPONENTS:
        fieldnames.extend(
            [
                f"reference_{key}_hartree",
                f"model_{key}_hartree",
                f"signed_error_{key}_ev_per_atom",
                f"absolute_error_{key}_ev_per_atom",
            ]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output: dict[str, float | int | str] = {
                "dataset_id": row["dataset_id"],
                "natm": row["natm"],
            }
            natm = int(row["natm"])
            for key, _label in COMPONENTS:
                reference = float(row[f"reference_{key}"])
                model = float(row[f"model_{key}"])
                signed_error = (model - reference) / natm * HARTREE_TO_EV
                output[f"reference_{key}_hartree"] = reference
                output[f"model_{key}_hartree"] = model
                output[f"signed_error_{key}_ev_per_atom"] = signed_error
                output[f"absolute_error_{key}_ev_per_atom"] = abs(signed_error)
            writer.writerow(output)


def verify_text_layout(fig: plt.Figure) -> None:
    """Reject non-tick text collisions before publication exports are written."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ticks = {
        text
        for ax in fig.axes
        for text in ax.get_xticklabels(which="both")
        + ax.get_yticklabels(which="both")
    }
    texts = [
        (text, text.get_window_extent(renderer))
        for text in fig.findobj(mpl.text.Text)
        if text.get_visible() and text.get_text().strip()
    ]
    overlaps = [
        (first.get_text(), second.get_text())
        for index, (first, first_box) in enumerate(texts)
        for second, second_box in texts[index + 1 :]
        if first_box.overlaps(second_box)
        and first not in ticks
        and second not in ticks
    ]
    if overlaps:
        raise RuntimeError(f"Overlapping figure text detected: {overlaps[:3]}")


def validate_svg_text(path: Path) -> None:
    if "<text" not in path.read_text(encoding="utf-8"):
        raise RuntimeError("SVG export contains no editable text nodes")


def draw_figure(
    arrays: dict[str, np.ndarray], summary: dict[str, Any], max_qm9_atoms: int,
    size_bin_width: int
) -> plt.Figure:
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.75))
    fig.subplots_adjust(
        left=0.115,
        right=0.985,
        bottom=0.105,
        top=0.945,
        hspace=0.46,
        wspace=0.42,
    )
    grid = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=(1.05, 1.0),
        hspace=0.42,
        wspace=0.38,
    )
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[1, 2])

    plot_size_error(
        ax_a,
        arrays["natm"],
        arrays["absolute_error_mev_atom"],
        max_qm9_atoms,
        size_bin_width,
    )
    plot_identity(
        ax_b,
        arrays["reference_energy_ev_atom"],
        arrays["model_energy_ev_atom"],
        float(summary["total_energy_per_atom_r2"]),
        float(summary["total_energy_mae_mev_per_atom"]),
    )
    plot_cdf(
        ax_c,
        arrays["absolute_error_mev_atom"],
        float(summary["total_energy_median_absolute_error_mev_per_atom"]),
        float(summary["total_energy_p90_absolute_error_mev_per_atom"]),
    )
    plot_component_mae(ax_d, summary["component_mae_ev_per_atom"])

    add_panel_label(ax_a, "a", x=-0.018)
    add_panel_label(ax_b, "b")
    add_panel_label(ax_c, "c")
    add_panel_label(ax_d, "d")
    return fig


def main() -> None:
    args = parse_args()
    results_path = args.results.expanduser().resolve()
    output_stem = args.output_stem.expanduser().resolve().with_suffix("")
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    records, audit = read_latest_successful_records(results_path)
    rows = build_analysis_rows(records, args.max_qm9_atoms)
    summary, arrays = calculate_statistics(rows, audit, args.max_qm9_atoms)

    apply_figure_style()
    fig = draw_figure(
        arrays,
        summary,
        args.max_qm9_atoms,
        args.size_bin_width,
    )
    verify_text_layout(fig)

    source_path = output_stem.with_name(output_stem.name + "_source_data.csv")
    summary_path = output_stem.with_name(output_stem.name + "_summary.json")
    export_source_data(rows, source_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    output_paths = {
        suffix: output_stem.with_suffix(f".{suffix}")
        for suffix in ("svg", "pdf", "png", "tiff")
    }
    for suffix, path in output_paths.items():
        kwargs = {"dpi": 600} if suffix in {"png", "tiff"} else {}
        fig.savefig(path, pad_inches=0.035, **kwargs)
    validate_svg_text(output_paths["svg"])
    plt.close(fig)

    print(json.dumps(summary, indent=2, sort_keys=True))
    for path in (*output_paths.values(), source_path, summary_path):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
