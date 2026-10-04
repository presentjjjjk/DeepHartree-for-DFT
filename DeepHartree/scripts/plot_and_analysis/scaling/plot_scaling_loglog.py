#!/usr/bin/env python3
"""Plot measured scaling timings and log-log power-law fits.

The AD and Hybrid method series subtract their own reported grid-construction
time. PySCF CPU and PySCF CPU-DF subtract the matching separately benchmarked
CPU level-3 grid time; GPU4PySCF and GPU4PySCF-DF subtract the matching AD
level-3 grid time. Matching is performed for the same sample and repeat. The
separate AD density-inference series uses its reported component time. Each
marker is the mean time at one molecular size and error bars show the sample
standard deviation across successful repeats.
For each method and molecular family, the smallest molecular size is omitted
and at most the next six sizes are shown and fitted. Markers are not
connected. Ordinary least squares is applied to

    log10(t) = log10(A) + n log10(N),

so the fitted line represents t = A N**n. Fits span only the measured,
successful data range; failed, errored, and unconverged rows are excluded. For
reference, complete wall-time scaling is written to the notes Markdown file.
CPU result files are included automatically when available.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR.parents[1] / "scaling" / "results"
DEFAULT_OUTPUT_STEM = SCRIPT_DIR / "scaling_wall_clock_loglog"


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    filename: str
    color: str
    marker: str
    linestyle: str
    time_source: str = "full_wall"
    open_marker: bool = False


# The original figure's black/blue/teal/purple palette is retained. The two
# GPU-only baselines use muted orange/red additions that remain distinguishable
# from the model series and in common color-vision deficiencies.
METHODS = (
    MethodSpec("pyscf-cpu", "PySCF CPU", "pyscf-cpu.csv", "#272727", "o", "-"),
    MethodSpec(
        "pyscf-cpu-df",
        "PySCF CPU (DF)",
        "pyscf-cpu-df.csv",
        "#3775BA",
        "s",
        "--",
    ),
    MethodSpec("pyscf-gpu", "GPU4PySCF", "pyscf-gpu.csv", "#D88731", "P", "-"),
    MethodSpec(
        "pyscf-gpu-df",
        "GPU4PySCF (DF)",
        "pyscf-gpu-df.csv",
        "#C65D57",
        "X",
        "--",
    ),
    MethodSpec("ad", "AD model", "ad.csv", "#42949E", "D", "-."),
    MethodSpec(
        "ad-density",
        "AD density inference",
        "ad.csv",
        "#76B7BF",
        "v",
        "--",
        time_source="density_inference_seconds",
        open_marker=True,
    ),
    MethodSpec("hybrid", "Hybrid model", "hybrid.csv", "#9A4D8E", "^", ":"),
)

SYSTEMS = (
    ("alkane", "Linear alkanes", "a"),
    ("peg", "Poly(ethylene glycol)", "b"),
)

X_LABELS = {
    "natm": "Number of atoms",
    "nao": "Number of atomic orbitals",
}

N_POINTS_AFTER_FIRST = 6


@dataclass(frozen=True)
class Aggregate:
    method: str
    system: str
    sample_id: str
    natm: int
    nao: int
    n_runs: int
    timing_definition: str
    mean_raw_wall_seconds: float
    mean_grid_seconds: float | None
    mean_fit_seconds: float
    std_fit_seconds: float


@dataclass(frozen=True)
class Fit:
    method: str
    system: str
    x_metric: str
    timing_definition: str
    n_points: int
    exponent: float
    log10_prefactor: float
    prefactor: float
    r_squared: float
    x_min: float
    x_max: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing scaling benchmark CSV files.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=DEFAULT_OUTPUT_STEM,
        help="Output path without an extension.",
    )
    parser.add_argument(
        "--x-axis",
        choices=tuple(X_LABELS),
        default="natm",
        help="Size variable used for the log-log fit (default: natm).",
    )
    parser.add_argument(
        "--min-fit-points",
        type=int,
        default=3,
        help="Minimum number of molecular sizes required for a fit.",
    )
    args = parser.parse_args()
    if args.min_fit_points < 2:
        parser.error("--min-fit-points must be at least 2")
    return args


def apply_figure_style() -> None:
    """Set the publication style while preserving the previous figure look."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "legend.fontsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "legend.frameon": False,
            "lines.linewidth": 1.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def read_successful_rows(
    path: Path, timing_column: str = "wall_seconds"
) -> tuple[list[dict[str, str]], Counter[str]]:
    rows: list[dict[str, str]] = []
    statuses: Counter[str] = Counter()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "sample_id",
            "system",
            "natm",
            "nao",
            "repeat",
            "status",
            timing_column,
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            status = row.get("status", "")
            statuses[status] += 1
            if status != "ok":
                continue
            try:
                if float(row[timing_column]) <= 0:
                    raise ValueError(f"{timing_column} must be positive")
                int(row["natm"])
                int(row["nao"])
                int(row["repeat"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid successful timing row in {path}: {row}"
                ) from error
            rows.append(row)
    return rows, statuses


def load_aggregates(
    results_dir: Path,
) -> tuple[list[Aggregate], list[MethodSpec], dict[str, Counter[str]], list[str]]:
    aggregates: list[Aggregate] = []
    available: list[MethodSpec] = []
    status_counts: dict[str, Counter[str]] = {}
    missing_files: list[str] = []

    # The PySCF CPU baselines do not report grid construction inside their wall
    # timer CSVs. Pair each successful repeat with the dedicated level-3 CPU
    # grid benchmark for the same molecule and repeat.
    cpu_grid_by_repeat: dict[tuple[str, str, int, int, int], float] = {}
    cpu_grid_path = results_dir / "pyscf-cpu-grid.csv"
    if cpu_grid_path.is_file():
        cpu_grid_rows, cpu_grid_statuses = read_successful_rows(
            cpu_grid_path, timing_column="grid_seconds"
        )
        status_counts["pyscf-cpu-grid"] = cpu_grid_statuses
        for row in cpu_grid_rows:
            grid_text = row.get("grid_seconds", "").strip()
            if not grid_text:
                continue
            key = (
                row["system"],
                row["sample_id"],
                int(row["natm"]),
                int(row["nao"]),
                int(row["repeat"]),
            )
            cpu_grid_by_repeat[key] = float(grid_text)

    # GPU4PySCF constructs the same level-3 grid internally, but does not report
    # a separate grid timer. Pair each successful baseline repeat with the AD
    # level-3 grid timer for the same molecule and repeat.
    ad_grid_by_repeat: dict[tuple[str, str, int, int, int], float] = {}
    ad_path = results_dir / "ad.csv"
    if ad_path.is_file():
        ad_rows, _ = read_successful_rows(ad_path)
        for row in ad_rows:
            grid_text = row.get("grid_seconds", "").strip()
            if not grid_text:
                continue
            key = (
                row["system"],
                row["sample_id"],
                int(row["natm"]),
                int(row["nao"]),
                int(row["repeat"]),
            )
            ad_grid_by_repeat[key] = float(grid_text)

    for spec in METHODS:
        path = results_dir / spec.filename
        if not path.is_file():
            missing_files.append(spec.filename)
            continue
        rows, statuses = read_successful_rows(path)
        status_counts[spec.key] = statuses
        if not rows:
            continue
        if spec.time_source != "full_wall" and spec.time_source not in rows[0]:
            raise ValueError(
                f"{path} is missing component column {spec.time_source!r}"
            )
        available.append(spec)
        groups: dict[
            tuple[str, str, int, int],
            list[tuple[int, float, float | None, float | None]],
        ] = defaultdict(list)
        for row in rows:
            key = (
                row["system"],
                row["sample_id"],
                int(row["natm"]),
                int(row["nao"]),
            )
            grid_text = row.get("grid_seconds", "").strip()
            grid_seconds = float(grid_text) if grid_text else None
            if spec.key in {"pyscf-cpu", "pyscf-cpu-df"}:
                repeat_key = (*key, int(row["repeat"]))
                try:
                    grid_seconds = cpu_grid_by_repeat[repeat_key]
                except KeyError as error:
                    raise ValueError(
                        "Missing matching PySCF CPU level-3 grid timing for "
                        f"{spec.key}, {row['sample_id']}, repeat={row['repeat']}"
                    ) from error
            elif spec.key in {"pyscf-gpu", "pyscf-gpu-df"}:
                repeat_key = (*key, int(row["repeat"]))
                try:
                    grid_seconds = ad_grid_by_repeat[repeat_key]
                except KeyError as error:
                    raise ValueError(
                        "Missing matching AD level-3 grid timing for "
                        f"{spec.key}, {row['sample_id']}, repeat={row['repeat']}"
                    ) from error
            component_text = (
                row.get(spec.time_source, "").strip()
                if spec.time_source != "full_wall"
                else ""
            )
            component_seconds = float(component_text) if component_text else None
            groups[key].append(
                (
                    int(row["repeat"]),
                    float(row["wall_seconds"]),
                    grid_seconds,
                    component_seconds,
                )
            )
        for (system, sample_id, natm, nao), repeat_values in sorted(groups.items()):
            repeat_values.sort()
            if not repeat_values:
                continue
            raw_values = [
                wall for _repeat, wall, _grid, _component in repeat_values
            ]
            grid_values = [
                float(grid)
                for _repeat, _wall, grid, _component in repeat_values
                if grid is not None
            ]
            if spec.time_source != "full_wall":
                if not all(
                    component is not None
                    for _repeat, _wall, _grid, component in repeat_values
                ):
                    continue
                fit_values = [
                    float(component)
                    for _repeat, _wall, _grid, component in repeat_values
                ]
                timing_definition = spec.time_source
            elif spec.key in {"ad", "hybrid"}:
                if len(grid_values) != len(repeat_values):
                    raise ValueError(
                        f"Missing own grid timing for {spec.key}, {sample_id}"
                    )
                fit_values = [
                    wall - float(grid)
                    for _repeat, wall, grid, _component in repeat_values
                ]
                timing_definition = "wall_minus_own_grid"
            elif spec.key in {"pyscf-cpu", "pyscf-cpu-df"}:
                if len(grid_values) != len(repeat_values):
                    raise ValueError(
                        f"Missing CPU grid timing for {spec.key}, {sample_id}"
                    )
                fit_values = [
                    wall - float(grid)
                    for _repeat, wall, grid, _component in repeat_values
                ]
                timing_definition = "wall_minus_cpu_level3_grid"
            elif spec.key in {"pyscf-gpu", "pyscf-gpu-df"}:
                if len(grid_values) != len(repeat_values):
                    raise ValueError(
                        f"Missing AD grid timing for {spec.key}, {sample_id}"
                    )
                fit_values = [
                    wall - float(grid)
                    for _repeat, wall, grid, _component in repeat_values
                ]
                timing_definition = "wall_minus_ad_level3_grid"
            else:
                fit_values = raw_values
                timing_definition = "full_wall_grid_not_separately_reported"
            if any(value <= 0 for value in fit_values):
                raise ValueError(
                    f"Non-positive adjusted time for {spec.key}, {sample_id}"
                )
            aggregates.append(
                Aggregate(
                    method=spec.key,
                    system=system,
                    sample_id=sample_id,
                    natm=natm,
                    nao=nao,
                    n_runs=len(fit_values),
                    timing_definition=timing_definition,
                    mean_raw_wall_seconds=mean(raw_values),
                    mean_grid_seconds=mean(grid_values) if grid_values else None,
                    mean_fit_seconds=mean(fit_values),
                    std_fit_seconds=(
                        stdev(fit_values) if len(fit_values) > 1 else 0.0
                    ),
                )
            )
    if not available:
        raise FileNotFoundError(f"No supported result CSV files found in {results_dir}")
    return aggregates, available, status_counts, missing_files


def select_analysis_window(
    aggregates: list[Aggregate], n_points: int = N_POINTS_AFTER_FIRST
) -> list[Aggregate]:
    """Drop each series' smallest size and retain at most the next n sizes."""
    selected: list[Aggregate] = []
    series = {(row.method, row.system) for row in aggregates}
    for method, system in sorted(series):
        rows = sorted(
            (
                row
                for row in aggregates
                if row.method == method and row.system == system
            ),
            key=lambda row: (row.natm, row.nao, row.sample_id),
        )
        selected.extend(rows[1 : 1 + n_points])
    return selected


def fit_power_law(rows: list[Aggregate], x_metric: str) -> Fit:
    x = np.asarray([getattr(row, x_metric) for row in rows], dtype=np.float64)
    y = np.asarray([row.mean_fit_seconds for row in rows], dtype=np.float64)
    log_x = np.log10(x)
    log_y = np.log10(y)
    exponent, intercept = np.polyfit(log_x, log_y, deg=1)
    predicted = intercept + exponent * log_x
    residual = float(np.sum((log_y - predicted) ** 2))
    total = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return Fit(
        method=rows[0].method,
        system=rows[0].system,
        x_metric=x_metric,
        timing_definition=rows[0].timing_definition,
        n_points=len(rows),
        exponent=float(exponent),
        log10_prefactor=float(intercept),
        prefactor=float(10.0**intercept),
        r_squared=r_squared,
        x_min=float(x.min()),
        x_max=float(x.max()),
    )


def calculate_fits(
    aggregates: list[Aggregate],
    methods: list[MethodSpec],
    x_metric: str,
    min_fit_points: int,
) -> dict[tuple[str, str], Fit]:
    fits: dict[tuple[str, str], Fit] = {}
    for system, _title, _letter in SYSTEMS:
        for spec in methods:
            rows = sorted(
                (
                    row
                    for row in aggregates
                    if row.system == system and row.method == spec.key
                ),
                key=lambda row: getattr(row, x_metric),
            )
            if len(rows) >= min_fit_points:
                fits[(system, spec.key)] = fit_power_law(rows, x_metric)
    return fits


def calculate_full_wall_fits(
    aggregates: list[Aggregate],
    methods: list[MethodSpec],
    x_metric: str,
    min_fit_points: int,
) -> dict[tuple[str, str], Fit]:
    """Fit unadjusted complete wall times for Markdown reporting."""
    full_wall: list[Aggregate] = []
    for row in aggregates:
        if row.method == "ad-density":
            continue
        full_wall.append(
            Aggregate(
                method=row.method,
                system=row.system,
                sample_id=row.sample_id,
                natm=row.natm,
                nao=row.nao,
                n_runs=row.n_runs,
                timing_definition="full_wall_including_grid",
                mean_raw_wall_seconds=row.mean_raw_wall_seconds,
                mean_grid_seconds=row.mean_grid_seconds,
                mean_fit_seconds=row.mean_raw_wall_seconds,
                std_fit_seconds=0.0,
            )
        )
    wall_methods = [spec for spec in methods if spec.key != "ad-density"]
    return calculate_fits(full_wall, wall_methods, x_metric, min_fit_points)


def asymmetric_log_errors(rows: list[Aggregate]) -> np.ndarray:
    means = np.asarray([row.mean_fit_seconds for row in rows])
    stds = np.asarray([row.std_fit_seconds for row in rows])
    lower = np.minimum(stds, means * (1.0 - 1.0e-6))
    return np.vstack((lower, stds))


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.15,
        1.03,
        letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_panel(
    ax: plt.Axes,
    aggregates: list[Aggregate],
    methods: list[MethodSpec],
    fits: dict[tuple[str, str], Fit],
    system: str,
    title: str,
    letter: str,
    x_metric: str,
) -> None:
    handles: list[Line2D] = []
    for spec in methods:
        rows = sorted(
            (
                row
                for row in aggregates
                if row.system == system and row.method == spec.key
            ),
            key=lambda row: getattr(row, x_metric),
        )
        if not rows:
            continue
        x = np.asarray([getattr(row, x_metric) for row in rows], dtype=float)
        y = np.asarray([row.mean_fit_seconds for row in rows], dtype=float)
        ax.errorbar(
            x,
            y,
            yerr=asymmetric_log_errors(rows),
            fmt=spec.marker,
            linestyle="none",
            color=spec.color,
            markerfacecolor="white" if spec.open_marker else spec.color,
            markersize=4.3,
            markeredgecolor=spec.color if spec.open_marker else "white",
            markeredgewidth=0.45,
            elinewidth=0.7,
            capsize=1.8,
            capthick=0.7,
            zorder=3,
        )
        fit = fits.get((system, spec.key))
        if fit is not None:
            fit_x = np.geomspace(fit.x_min, fit.x_max, 160)
            fit_y = fit.prefactor * fit_x**fit.exponent
            ax.plot(
                fit_x,
                fit_y,
                color=spec.color,
                linestyle=spec.linestyle,
                linewidth=1.35,
                zorder=2,
            )
            label = rf"{spec.label} ($n={fit.exponent:.2f}$)"
        else:
            label = f"{spec.label} (fit pending)"
        handles.append(
            Line2D(
                [],
                [],
                color=spec.color,
                marker=spec.marker,
                linestyle=spec.linestyle if fit is not None else "none",
                linewidth=1.35,
                markersize=4.3,
                markerfacecolor="white" if spec.open_marker else spec.color,
                markeredgecolor=spec.color if spec.open_marker else "white",
                markeredgewidth=0.45,
                label=label,
            )
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(False, which="both")
    ax.set_axisbelow(True)
    ax.set_title(title, pad=6)
    ax.set_xlabel(X_LABELS[x_metric])
    ax.tick_params(which="major", pad=2.0)
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        handlelength=2.1,
        handletextpad=0.5,
        columnspacing=0.8,
        borderaxespad=0.0,
        labelspacing=0.32,
    )
    panel_letter(ax, letter)


def write_aggregate_data(path: Path, aggregates: list[Aggregate]) -> None:
    fields = tuple(Aggregate.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: getattr(row, field) for field in fields} for row in aggregates
        )


def write_fit_data(path: Path, fits: Iterable[Fit]) -> None:
    fields = tuple(Fit.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: getattr(row, field) for field in fields} for row in fits
        )


def write_notes(
    path: Path,
    x_metric: str,
    status_counts: dict[str, Counter[str]],
    missing_files: list[str],
    full_wall_fits: dict[tuple[str, str], Fit],
) -> None:
    exclusions = []
    for method, counts in status_counts.items():
        excluded = {key: value for key, value in counts.items() if key != "ok" and value}
        if excluded:
            exclusions.append(f"  - `{method}`: {excluded}")
    missing_text = ", ".join(f"`{name}`" for name in missing_files) or "none"
    full_wall_rows = []
    for (system, method), fit in sorted(full_wall_fits.items()):
        full_wall_rows.append(
            f"| {system} | {method} | {fit.n_points} | {fit.exponent:.4f} | "
            f"{fit.r_squared:.4f} |"
        )
    full_wall_table = (
        "| Molecular family | Method | Points | Exponent $n$ | $R^2$ |\n"
        "|---|---:|---:|---:|---:|\n"
        + ("\n".join(full_wall_rows) if full_wall_rows else "| none | none | 0 | NA | NA |")
    )
    path.write_text(
        "# Log-log scaling figure notes\n\n"
        "- The plotted AD and Hybrid times subtract their own `grid_seconds`. "
        "PySCF CPU and PySCF CPU-DF subtract the separately benchmarked PySCF "
        "CPU level-3 `grid_seconds`; GPU4PySCF and GPU4PySCF-DF subtract the AD "
        "level-3 `grid_seconds`. External grid timings are matched by molecule "
        "and repeat because the baseline wall-time CSV files do not expose grid "
        "construction separately.\n"
        "- `AD density inference` is a separate series read directly from "
        "`density_inference_seconds`; it contains the AD density-field inference "
        "stage and does not include grid construction or density-matrix assembly.\n"
        "- Each marker is the arithmetic mean of the resulting per-run times at "
        "one molecular size; error bars are the sample standard deviation.\n"
        f"- For every method and molecular family, the smallest molecular size is "
        f"omitted entirely. The plot and fits use at most the next "
        f"{N_POINTS_AFTER_FIRST} available sizes; a method with fewer measured "
        "sizes contributes every remaining size. All successful repeats at each "
        "retained size are averaged.\n"
        "- Markers are not connected. Each line is an independent ordinary "
        "least-squares fit in base-10 log space: `log10(t) = log10(A) + n "
        f"log10({x_metric})`. The displayed `n` is the fitted scaling exponent.\n"
        "- Fits use the aggregated mean at each molecular size and stop at the "
        "smallest/largest successful measured size; no extrapolation is shown.\n"
        "- Rows whose status is not `ok` are excluded from both plotted summaries "
        "and fits.\n"
        "\n## Complete wall-time scaling, including grid construction\n\n"
        "These supplementary fits use the original `wall_seconds` with the same "
        "successful rows, size-window selection, aggregation, and log-space OLS "
        "procedure as the figure. They are retained here and are not drawn in "
        "the main figure.\n\n"
        + full_wall_table
        + "\n\n"
        f"- Optional method files absent when this figure was generated: {missing_text}.\n"
        "- Excluded rows by method and recorded status:\n"
        + ("\n".join(exclusions) if exclusions else "  - none")
        + "\n",
        encoding="utf-8",
    )


def validate_export(fig: plt.Figure, svg_path: Path) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.width <= 0 or bounds.height <= 0:
            raise RuntimeError(f"Invisible text object: {text.get_text()!r}")
    svg = svg_path.read_text(encoding="utf-8")
    if "<text" not in svg:
        raise RuntimeError("SVG export has no editable text nodes")


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_stem = args.output_stem.expanduser().resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    apply_figure_style()

    all_aggregates, methods, status_counts, missing_files = load_aggregates(results_dir)
    aggregates = select_analysis_window(all_aggregates)
    fits = calculate_fits(
        aggregates, methods, args.x_axis, args.min_fit_points
    )
    full_wall_fits = calculate_full_wall_fits(
        aggregates, methods, args.x_axis, args.min_fit_points
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), sharey=True)
    for ax, (system, title, letter) in zip(axes, SYSTEMS):
        draw_panel(
            ax,
            aggregates,
            methods,
            fits,
            system,
            title,
            letter,
            args.x_axis,
        )
    axes[0].set_ylabel("Adjusted wall-clock time (s)")
    fig.text(
        0.995,
        0.01,
        "mean ± s.d.; grid-build time subtracted for all methods",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.36, top=0.94, wspace=0.16)

    output_paths = {
        extension: output_stem.with_suffix(f".{extension}")
        for extension in ("svg", "pdf", "png", "tiff")
    }
    for extension, path in output_paths.items():
        kwargs = {"dpi": 600} if extension in {"png", "tiff"} else {}
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
    validate_export(fig, output_paths["svg"])
    plt.close(fig)

    aggregate_path = output_stem.with_name(output_stem.name + "_source_data.csv")
    fit_path = output_stem.with_name(output_stem.name + "_fits.csv")
    notes_path = output_stem.with_name(output_stem.name + "_notes.md")
    write_aggregate_data(aggregate_path, aggregates)
    write_fit_data(
        fit_path,
        sorted(fits.values(), key=lambda value: (value.system, value.method)),
    )
    write_notes(
        notes_path,
        args.x_axis,
        status_counts,
        missing_files,
        full_wall_fits,
    )

    for path in (*output_paths.values(), aggregate_path, fit_path, notes_path):
        print(f"Wrote {path}")
    if missing_files:
        print("Optional result files not yet present: " + ", ".join(missing_files))


if __name__ == "__main__":
    main()
