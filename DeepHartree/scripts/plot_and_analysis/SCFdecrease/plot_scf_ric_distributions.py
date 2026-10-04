#!/usr/bin/env python3
"""Plot comparable SCF iteration-count ratios for three QM9 basis sets.

RIC is the hybrid-density-matrix SCF iteration count divided by the reference
SCF iteration count. Values below one indicate fewer iterations. Only rows
marked successful, converged, and RIC-comparable enter the histograms.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parents[1] / "SCF_decrease" / "results"
DEFAULT_OUTPUT_STEM = SCRIPT_DIR / "scf_ric_distributions"
BASIS_SETS = ("def2-svp", "def2-tzvp", "def2-qzvp")
BASIS_LABELS = ("def2-SVP", "def2-TZVP", "def2-QZVP")
BINS = np.arange(0.625, 1.326, 0.025)
BASIS_COLORS = {
    "def2-svp": ("#89B4D1", "#4D83A8"),
    "def2-tzvp": ("#91C3B0", "#4F927D"),
    "def2-qzvp": ("#C6A9CE", "#956A9F"),
}
REFERENCE_COLOR = "#767676"


def apply_figure_style() -> None:
    """Apply the figure-style skill's compact role-based typography."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def load_ric(path: Path, basis: str) -> tuple[np.ndarray, int]:
    """Read successful and directly comparable RIC values from one CSV."""
    values: list[float] = []
    total_rows = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "basis", "status", "scf_converged", "comparison", "ric",
            "reference_iterations", "hybrid_scf_iterations",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            total_rows += 1
            if row["basis"] != basis:
                raise ValueError(f"{path}:{line_number}: unexpected basis {row['basis']!r}")
            if not (
                row["status"] == "ok"
                and row["scf_converged"] == "True"
                and row["comparison"] == "ric"
            ):
                continue
            try:
                ric = float(row["ric"])
                reference = int(row["reference_iterations"])
                hybrid = int(row["hybrid_scf_iterations"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid RIC or iteration count") from exc
            if reference <= 0 or hybrid < 0 or not math.isfinite(ric):
                raise ValueError(f"{path}:{line_number}: invalid RIC or iteration count")
            if not math.isclose(ric, hybrid / reference, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"{path}:{line_number}: RIC disagrees with iteration counts")
            values.append(ric)
    if not values:
        raise ValueError(f"{path}: no converged, RIC-comparable rows")
    return np.asarray(values), total_rows


def raw_kde_percent_per_bin(
    values: np.ndarray, grid: np.ndarray, bandwidth: float
) -> np.ndarray:
    """Evaluate a Gaussian KDE on raw RIC values, scaled to histogram percent/bin."""
    kernel_sum = np.zeros_like(grid)
    for start in range(0, len(values), 2048):
        sample = values[start:start + 2048]
        distance = (grid[:, None] - sample[None, :]) / bandwidth
        kernel_sum += np.exp(-0.5 * distance**2).sum(axis=1)
    bin_width = BINS[1] - BINS[0]
    return kernel_sum * (100.0 * bin_width / (len(values) * bandwidth * math.sqrt(2 * math.pi)))


def plot_distributions(
    data: dict[str, np.ndarray], output_stem: Path, kde_bandwidth: float
) -> None:
    apply_figure_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), sharex=True, sharey=True)
    peak = max(
        np.histogram(values, bins=BINS)[0].max() * 100.0 / len(values)
        for values in data.values()
    )
    upper_y = math.ceil(peak * 1.12 / 5) * 5

    for letter, basis, label, ax in zip("abc", BASIS_SETS, BASIS_LABELS, axes):
        values = data[basis]
        fill_color, line_color = BASIS_COLORS[basis]
        grid = np.linspace(BINS[0], BINS[-1], 500)
        kde = raw_kde_percent_per_bin(values, grid, kde_bandwidth)
        ax.hist(
            values, bins=BINS, weights=np.full(len(values), 100.0 / len(values)),
            color=fill_color, alpha=0.55,
            edgecolor="white", linewidth=0.35, zorder=2,
        )
        ax.plot(grid, kde, color=line_color, alpha=1.0,
                linewidth=1.35, zorder=4, label="Raw-data KDE")
        ax.axvline(1.0, color=REFERENCE_COLOR, linestyle="--", linewidth=0.9, zorder=3)
        ax.set_xlim(0.62, 1.30)
        ax.set_ylim(0, upper_y)
        ax.set_xticks((0.7, 0.8, 0.9, 1.0, 1.1, 1.2))
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left", pad=8, color="black")
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9,
                fontweight="bold", ha="left", va="bottom")
        ax.text(
            0.98, 0.96,
            f"n = {len(values):,}\nRIC < 1: {100 * np.mean(values < 1):.1f}%\n"
            f"Mean RIC: {np.mean(values):.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            color="#4D4D4D", linespacing=1.35,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 0.2},
        )
        ax.set_xlabel("RIC")

    axes[0].set_ylabel("Molecules (%)")
    axes[0].legend(loc="upper left", fontsize=7, bbox_to_anchor=(0.01, 0.99),
                   handlelength=1.4, handletextpad=0.4, borderaxespad=0.2)
    # A single label identifies the dashed threshold in every shared-axis panel.
    axes[0].text(1.01, 0.52, "RIC = 1", transform=axes[0].get_xaxis_transform(),
                 color=REFERENCE_COLOR, fontsize=7, ha="left", va="center")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.22, top=0.85, wspace=0.16)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension, kwargs in (
        ("svg", {}), ("pdf", {}), ("png", {"dpi": 300}),
        ("tiff", {"dpi": 300}),
    ):
        fig.savefig(output_stem.with_suffix(f".{extension}"),
                    bbox_inches="tight", pad_inches=0.04, **kwargs)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                        help="Directory containing one subdirectory per basis set.")
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM,
                        help="Output path without a file extension.")
    parser.add_argument("--kde-bandwidth", type=float, default=0.015,
                        help="Gaussian kernel width on raw RIC values, in RIC units "
                             "(default: 0.015; smaller values give sharper peaks).")
    args = parser.parse_args()
    if not math.isfinite(args.kde_bandwidth) or args.kde_bandwidth <= 0:
        parser.error("--kde-bandwidth must be a finite, positive number")

    data: dict[str, np.ndarray] = {}
    summary: dict[str, dict[str, float | int]] = {}
    for basis in BASIS_SETS:
        values, total = load_ric(args.results_dir / basis / "scf_iterations.csv", basis)
        data[basis] = values
        summary[basis] = {
            "input_rows": total,
            "ric_comparable": len(values),
            "mean_ric": float(np.mean(values)),
            "median_ric": float(np.median(values)),
            "fraction_ric_below_one": float(np.mean(values < 1)),
        }
    plot_distributions(data, args.output_stem, args.kde_bandwidth)
    args.output_stem.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    for basis, stats in summary.items():
        print(f"{basis}: {stats['ric_comparable']:,}/{stats['input_rows']:,} comparable; "
              f"mean RIC {stats['mean_ric']:.4f}")
    print(f"Figure: {args.output_stem}")


if __name__ == "__main__":
    main()
