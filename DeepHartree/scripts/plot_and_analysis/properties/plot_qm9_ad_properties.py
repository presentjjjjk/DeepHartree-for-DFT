#!/usr/bin/env python3
"""Plot QM9 AD prediction--reference relationships for nine properties.

The figure is a 3 x 3 grid for the total energy, four energy components, three
orbital quantities, and the dipole-moment magnitude.  Each panel combines a
prediction--reference scatter with marginal histograms of the reference values
(top) and predicted values (right).

The script currently targets QM9 and the AD method.  The orbital basis is
selectable so that the same analysis can be regenerated as additional QM9 AD
calculations become available.

Example
-------
python DeepHartree/scripts/plot_and_analysis/properties/plot_qm9_ad_properties.py

python DeepHartree/scripts/plot_and_analysis/properties/plot_qm9_ad_properties.py \
    --basis def2-tzvp
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable


HARTREE_TO_EV = 27.211386245988
AU_DIPOLE_TO_DEBYE = 2.541746473

FIGURE_WIDTH_MM = 183.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
FIGURE_HEIGHT_IN = 6.80
PUBLICATION_DPI = 600

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = (
    SCRIPT_DIR.parents[1] / "dm_construction_and_property_calculation" / "results"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR

DATASET = "qm9"
METHOD = "ad"


@dataclass(frozen=True)
class PropertySpec:
    key: str
    label: str
    plain_name: str
    prediction_location: str
    prediction_key: str
    reference_keys: tuple[str, ...]
    transform: str
    parity_unit: str
    mae_unit: str
    mae_scale: float
    color: str


# The tuple order is the 3 x 3 panel order.
PROPERTY_SPECS = (
    PropertySpec(
        "total_energy", r"$E_{\mathrm{tot}}$", "Total energy", "prediction",
        "total_energy", ("total_energy", "energy"), "energy", r"eV atom$^{-1}$",
        r"meV atom$^{-1}$", 1_000.0, "#B49A57",
    ),
    PropertySpec(
        "E_kin", r"$E_{\mathrm{kin}}$", "Kinetic energy", "prediction", "E_kin",
        ("E_kin",), "energy", r"eV atom$^{-1}$", r"meV atom$^{-1}$", 1_000.0,
        "#5F7F9F",
    ),
    PropertySpec(
        "E_ne", r"$E_{\mathrm{ne}}$", "Electron-nuclear energy", "prediction",
        "E_ne", ("E_ne",), "energy", r"eV atom$^{-1}$", r"meV atom$^{-1}$",
        1_000.0, "#B47E5F",
    ),
    PropertySpec(
        "E_J", r"$E_J$", "Coulomb energy", "prediction", "E_J", ("E_J",),
        "energy", r"eV atom$^{-1}$", r"meV atom$^{-1}$", 1_000.0, "#6E9074",
    ),
    PropertySpec(
        "E_xc", r"$E_{\mathrm{xc}}$", "Exchange-correlation energy", "prediction",
        "E_xc", ("E_xc",), "energy", r"eV atom$^{-1}$", r"meV atom$^{-1}$",
        1_000.0, "#AA7279",
    ),
    PropertySpec(
        "homo", "HOMO", "HOMO energy", "prediction", "homo", ("homo",),
        "orbital", "eV", "meV", 1_000.0, "#679394",
    ),
    PropertySpec(
        "lumo", "LUMO", "LUMO energy", "prediction", "lumo", ("lumo",),
        "orbital", "eV", "meV", 1_000.0, "#8174A0",
    ),
    PropertySpec(
        "gap", "Gap", "HOMO-LUMO gap", "prediction", "gap",
        ("gap", "homo_lumo_gap"), "orbital", "eV", "meV", 1_000.0, "#AD896C",
    ),
    PropertySpec(
        "dipole_magnitude", r"$|\mu|$", "Dipole-moment magnitude", "prediction",
        "dipole_magnitude", ("dipole_magnitude",), "dipole", "D", "D", 1.0,
        "#4C78A8",
    ),
)


@dataclass(frozen=True)
class PropertyData:
    spec: PropertySpec
    dataset_ids: tuple[str, ...]
    reference: np.ndarray
    prediction: np.ndarray
    mae: float
    r2: float | None

    @property
    def signed_error(self) -> np.ndarray:
        return self.prediction - self.reference

    @property
    def absolute_error(self) -> np.ndarray:
        return np.abs(self.signed_error)


def apply_figure_style() -> None:
    """Apply the repository's compact publication style."""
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
            "axes.titlelocation": "center",
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#666666",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.fontsize": 6.4,
            "legend.frameon": False,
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


def normalized_basis(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def default_input_path(results_root: Path, basis: str) -> Path:
    return results_root / DATASET / METHOD / normalized_basis(basis) / "properties.jsonl"


def read_latest_records(path: Path, basis: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the latest reference-available row for every molecule."""
    latest: dict[str, dict[str, Any]] = {}
    total_rows = 0
    unavailable_rows = 0
    observed = Counter()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
            if not row.get("reference_available", True):
                unavailable_rows += 1
                continue
            try:
                dataset_id = str(row["dataset_id"])
                metadata = (
                    str(row["dataset"]).lower(),
                    str(row["method"]).lower(),
                    normalized_basis(str(row["basis"])),
                )
            except KeyError as exc:
                raise ValueError(f"Missing metadata field {exc} in {path}:{line_number}") from exc
            if not dataset_id:
                raise ValueError(f"Empty dataset_id in {path}:{line_number}")
            observed[metadata] += 1
            latest[dataset_id] = row

    expected = (DATASET, METHOD, normalized_basis(basis))
    if set(observed) != {expected}:
        raise ValueError(
            f"Expected only dataset/method/basis={expected}, found {sorted(observed)}"
        )
    if not latest:
        raise ValueError(f"No reference-available records found in {path}")
    return list(latest.values()), {
        "input_rows": total_rows,
        "reference_unavailable_rows": unavailable_rows,
        "unique_records": len(latest),
        "duplicate_records_replaced": total_rows - unavailable_rows - len(latest),
    }


def first_present(mapping: dict[str, Any], keys: Sequence[str]) -> float:
    for key in keys:
        if key in mapping:
            return float(mapping[key])
    raise KeyError(" or ".join(keys))


def transformed_pair(row: dict[str, Any], spec: PropertySpec) -> tuple[float, float]:
    prediction_container = row if spec.prediction_location == "top" else row["prediction"]
    predicted = float(prediction_container[spec.prediction_key])

    if spec.transform == "constant_one":
        reference = 1.0
        factor = 1.0
    elif spec.transform == "constant_zero":
        reference = 0.0
        factor = 1.0
    else:
        reference = first_present(row["reference"], spec.reference_keys)
        if spec.transform == "energy":
            natm = int(row["natm"])
            if natm <= 0:
                raise ValueError("natm must be positive")
            factor = HARTREE_TO_EV / natm
        elif spec.transform == "orbital":
            factor = HARTREE_TO_EV
        elif spec.transform == "dipole":
            factor = AU_DIPOLE_TO_DEBYE
        else:
            raise ValueError(f"Unsupported transform {spec.transform!r}")

    predicted *= factor
    reference *= factor
    if not (math.isfinite(predicted) and math.isfinite(reference)):
        raise ValueError("non-finite transformed value")
    return predicted, reference


def calculate_property_data(records: Iterable[dict[str, Any]]) -> list[PropertyData]:
    records = list(records)
    results: list[PropertyData] = []
    for spec in PROPERTY_SPECS:
        dataset_ids: list[str] = []
        prediction: list[float] = []
        reference: list[float] = []
        for row in records:
            try:
                predicted, target = transformed_pair(row, spec)
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
            dataset_ids.append(str(row["dataset_id"]))
            prediction.append(predicted)
            reference.append(target)
        if len(prediction) < 2:
            raise ValueError(
                f"Property {spec.key!r} has only {len(prediction)} finite paired values"
            )
        predicted_array = np.asarray(prediction, dtype=float)
        reference_array = np.asarray(reference, dtype=float)
        residual = predicted_array - reference_array
        denominator = float(np.sum((reference_array - reference_array.mean()) ** 2))
        r2 = (
            float(1.0 - np.sum(residual**2) / denominator)
            if denominator > np.finfo(float).eps
            else None
        )
        results.append(
            PropertyData(
                spec=spec,
                dataset_ids=tuple(dataset_ids),
                reference=reference_array,
                prediction=predicted_array,
                mae=float(np.mean(np.abs(residual))),
                r2=r2,
            )
        )
    return results


def square_limits(reference: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    values = np.concatenate((reference, prediction))
    low = float(values.min())
    high = float(values.max())
    span = high - low
    if span <= np.finfo(float).eps:
        span = max(abs(low), 1.0) * 0.1
    padding = 0.045 * span
    return low - padding, high + padding


def formatted_mae(result: PropertyData, *, compact: bool = False) -> str:
    value = result.mae * result.spec.mae_scale
    if result.spec.key == "dipole_magnitude":
        number = f"{value:.3f}"
    elif result.spec.key in {"O_occ", "delta_FP"}:
        number = f"{value:.3f}"
    else:
        number = f"{value:.2f}"
    if compact:
        return f"{number} {result.spec.mae_unit}"
    return f"MAE = {number} {result.spec.mae_unit}"


def add_panel_label(ax: plt.Axes, label: str, *, x: float = -0.14) -> None:
    ax.text(
        x, 1.035, label, transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8.2, fontweight="bold", clip_on=False,
    )


def draw_joint_panel(
    fig: plt.Figure,
    slot,
    result: PropertyData,
    index: int,
) -> None:
    """Draw one parity scatter with top and right marginal histograms."""
    main_ax = fig.add_subplot(slot)
    divider = make_axes_locatable(main_ax)
    margin_size = "22%"
    margin_pad = 0.035
    top_ax = divider.append_axes(
        "top", size=margin_size, pad=margin_pad, sharex=main_ax
    )
    right_ax = divider.append_axes(
        "right", size=margin_size, pad=margin_pad, sharey=main_ax
    )

    low, high = square_limits(result.reference, result.prediction)
    bins = np.linspace(low, high, 31)
    histogram_style = {
        "color": result.spec.color,
        "alpha": 0.34,
        "edgecolor": result.spec.color,
        "linewidth": 0.18,
    }
    top_ax.hist(result.reference, bins=bins, **histogram_style)
    right_ax.hist(
        result.prediction,
        bins=bins,
        orientation="horizontal",
        **histogram_style,
    )

    main_ax.scatter(
        result.reference,
        result.prediction,
        s=1.0,
        color=result.spec.color,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    main_ax.plot(
        [low, high], [low, high], color="#272727", lw=0.65,
        ls=(0, (2.4, 2.0)), zorder=1,
    )
    main_ax.set_xlim(low, high)
    main_ax.set_ylim(low, high)
    main_ax.set_aspect("equal", adjustable="box")
    top_ax.set_xlim(low, high)
    right_ax.set_ylim(low, high)

    top_ax.set_title(
        f"{result.spec.label} ({result.spec.parity_unit})", pad=7.0
    )
    r2_text = "undefined" if result.r2 is None else f"{result.r2:.3f}"
    main_ax.text(
        0.035,
        0.965,
        f"{formatted_mae(result)}\n$R^2$ = {r2_text}",
        transform=main_ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.55,
        color="#202020",
        linespacing=1.15,
    )

    for marginal_ax in (top_ax, right_ax):
        marginal_ax.tick_params(
            axis="both",
            which="both",
            bottom=False,
            left=False,
            labelbottom=False,
            labelleft=False,
        )
        for spine in marginal_ax.spines.values():
            spine.set_visible(False)
        marginal_ax.set_facecolor("none")

    row, column = divmod(index, 3)
    if row == 2:
        main_ax.set_xlabel("Reference")
    if column == 0:
        main_ax.set_ylabel("AD prediction")
    add_panel_label(top_ax, chr(ord("a") + index), x=-0.12)


def plot_figure(
    results: Sequence[PropertyData],
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    if len(results) != 9:
        raise ValueError(f"Expected 9 parity properties; found {len(results)}")

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN))
    grid = fig.add_gridspec(
        3,
        3,
        left=0.075,
        right=0.98,
        bottom=0.065,
        top=0.955,
        hspace=0.36,
        wspace=0.30,
    )
    for index, result in enumerate(results):
        draw_joint_panel(fig, grid[index // 3, index % 3], result, index)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        path = output_stem.with_suffix(f".{fmt}")
        kwargs: dict[str, Any] = {"format": fmt, "bbox_inches": "tight", "pad_inches": 0.025}
        if fmt in {"png", "tiff"}:
            kwargs["dpi"] = dpi
        if fmt == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)
        saved.append(path)
    plt.close(fig)
    return saved


def write_summary(
    path: Path,
    source: Path,
    basis: str,
    audit: dict[str, Any],
    results: Sequence[PropertyData],
) -> None:
    payload = {
        "dataset": DATASET,
        "method": METHOD,
        "basis": normalized_basis(basis),
        "source": str(source),
        **audit,
        "properties": {
            result.spec.key: {
                "display_name": result.spec.plain_name,
                "n": len(result.dataset_ids),
                "parity_unit": result.spec.parity_unit,
                "mae": result.mae * result.spec.mae_scale,
                "mae_unit": result.spec.mae_unit,
                "r2": result.r2,
            }
            for result in results
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_source_data(path: Path, results: Sequence[PropertyData]) -> None:
    fields = (
        "dataset_id",
        "property",
        "parity_unit",
        "reference",
        "prediction",
        "signed_error",
        "absolute_error",
        "absolute_error_over_mae",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for dataset_id, reference, prediction in zip(
                result.dataset_ids, result.reference, result.prediction
            ):
                error = float(prediction - reference)
                absolute_error = abs(error)
                writer.writerow(
                    {
                        "dataset_id": dataset_id,
                        "property": result.spec.key,
                        "parity_unit": result.spec.parity_unit,
                        "reference": float(reference),
                        "prediction": float(prediction),
                        "signed_error": error,
                        "absolute_error": absolute_error,
                        "absolute_error_over_mae": absolute_error / result.mae,
                    }
                )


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
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root containing results/<dataset>/<method>/<basis>/properties.jsonl.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Explicit properties.jsonl path; overrides --results-root.",
    )
    parser.add_argument(
        "--basis",
        default="def2-svp",
        help="QM9 AD orbital basis (default: def2-svp).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the figure, summary, and source-data table.",
    )
    parser.add_argument(
        "--formats",
        type=parse_formats,
        default=parse_formats("svg,pdf,png,tiff"),
        help="Comma-separated figure formats (default: svg,pdf,png,tiff).",
    )
    parser.add_argument("--dpi", type=int, default=PUBLICATION_DPI)
    parser.add_argument(
        "--skip-source-data",
        action="store_true",
        help="Do not write the long-form CSV used by the figure.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.dpi < 300:
        parser.error("--dpi must be at least 300 for publication output")

    basis = normalized_basis(args.basis)
    input_path = args.input or default_input_path(args.results_root, basis)
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    apply_figure_style()
    records, audit = read_latest_records(input_path, basis)
    results = calculate_property_data(records)

    stem_name = f"qm9_ad_{basis.replace('-', '_')}_properties"
    output_stem = args.output_dir / stem_name
    saved = plot_figure(results, output_stem, args.formats, args.dpi)
    summary_path = args.output_dir / f"{stem_name}_summary.json"
    write_summary(summary_path, input_path, basis, audit, results)

    source_path: Path | None = None
    if not args.skip_source_data:
        source_path = args.output_dir / f"{stem_name}_source_data.csv"
        write_source_data(source_path, results)

    print(f"Analyzed {audit['unique_records']} QM9 AD molecules ({basis}).")
    for result in results:
        r2 = "undefined" if result.r2 is None else f"{result.r2:.6f}"
        print(
            f"{result.spec.key:18s} n={len(result.dataset_ids):5d}  "
            f"MAE={formatted_mae(result, compact=True):>22s}  R2={r2}"
        )
    for path in saved:
        print(f"Wrote {path}")
    print(f"Wrote {summary_path}")
    if source_path is not None:
        print(f"Wrote {source_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
