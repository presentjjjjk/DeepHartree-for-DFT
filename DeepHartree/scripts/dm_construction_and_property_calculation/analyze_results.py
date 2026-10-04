#!/usr/bin/env python3
"""Build per-dataset R² and MAE tables from one-shot property results.

Both the legacy flat JSONL files and the current
``results/<dataset>/<method>/<basis>/properties.jsonl`` layout are supported.
Energy quantities are evaluated per atom and reported in meV/atom; orbital
energies are reported in meV. Each available dataset gets one R² table and
one MAE table, with basis/method combinations arranged in columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


HARTREE_TO_MEV = 27_211.386245988
AU_DIPOLE_TO_DEBYE = 2.541746473

BASIS_ORDER = ("def2-svp", "def2-tzvp", "def2-qzvp")
METHOD_ORDER = ("ad", "hybrid")
BASIS_LABELS = {
    "def2-svp": "def2-SVP",
    "def2-tzvp": "def2-TZVP",
    "def2-qzvp": "def2-QZVP",
}
METHOD_LABELS = {"ad": "AD", "hybrid": "Hybrid"}
DATASET_LABELS = {"qm9": "QM9", "vqm24": "VQM24"}

LEGACY_FILES = (
    "qm9-ad.jsonl",
    "qm9-hybrid.jsonl",
    "vqm24-ad.jsonl",
    "vqm24-hybrid.jsonl",
)

# name, display label, unit, prediction location, reference key, transform,
# and methods for which the metric is meaningful. ``top`` predictions live on
# the result record rather than under ``prediction``.
PROPERTY_SPECS = (
    (
        "total_energy",
        r"$E_{\mathrm{tot}}$",
        "meV/atom",
        "prediction",
        "total_energy",
        "energy",
        METHOD_ORDER,
    ),
    (
        "harris_energy",
        r"$E_{\mathrm{Harris}}$",
        "meV/atom",
        "prediction",
        "total_energy",
        "energy",
        ("ad",),
    ),
    (
        "E_kin",
        r"$E_{\mathrm{kin}}$",
        "meV/atom",
        "prediction",
        "E_kin",
        "energy",
        METHOD_ORDER,
    ),
    (
        "E_ne",
        r"$E_{\mathrm{ne}}$",
        "meV/atom",
        "prediction",
        "E_ne",
        "energy",
        METHOD_ORDER,
    ),
    ("E_J", r"$E_J$", "meV/atom", "prediction", "E_J", "energy", METHOD_ORDER),
    (
        "E_xc",
        r"$E_{\mathrm{xc}}$",
        "meV/atom",
        "prediction",
        "E_xc",
        "energy",
        METHOD_ORDER,
    ),
    ("homo", "HOMO", "meV", "prediction", "homo", "orbital", METHOD_ORDER),
    ("lumo", "LUMO", "meV", "prediction", "lumo", "orbital", METHOD_ORDER),
    ("gap", "Gap", "meV", "prediction", "gap", "orbital", METHOD_ORDER),
    (
        "O_occ",
        r"$O_{\mathrm{occ}}$",
        "dimensionless",
        "top",
        "constant_one",
        "identity",
        METHOD_ORDER,
    ),
    (
        "dipole_magnitude",
        r"$\mu$",
        "Debye",
        "prediction",
        "dipole_magnitude",
        "dipole",
        METHOD_ORDER,
    ),
    (
        "delta_FP",
        r"$\delta_{\mathrm{FP}}$",
        "dimensionless",
        "top",
        "constant_zero",
        "identity",
        METHOD_ORDER,
    ),
)


def normalized_basis(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def result_files(results_dir: Path) -> list[Path]:
    """Return supported result JSONL files, ordered so nested output wins."""
    legacy = [
        results_dir / name for name in LEGACY_FILES if (results_dir / name).is_file()
    ]
    nested = sorted(results_dir.glob("*/*/*/properties.jsonl"))
    files = legacy + nested
    if not files:
        raise FileNotFoundError(
            f"No result JSONL files found under {results_dir}; expected legacy "
            "<dataset>-<method>.jsonl files or <dataset>/<method>/<basis>/properties.jsonl"
        )
    return files


def load_grouped_rows(
    results_dir: Path,
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Load and deduplicate rows by dataset, basis, method, and molecule ID."""
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in result_files(results_dir):
        rows_from_file: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = (
            defaultdict(dict)
        )
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
                if not row.get("reference_available", True):
                    continue
                try:
                    dataset = str(row["dataset"]).lower()
                    basis = normalized_basis(str(row["basis"]))
                    method = str(row["method"]).lower()
                    molecule_id = str(row["dataset_id"])
                except KeyError as exc:
                    raise ValueError(
                        f"Missing grouping field {exc} in {path}:{line_number}"
                    ) from exc
                rows_from_file[(dataset, basis, method)][molecule_id] = row
        for key, file_rows in rows_from_file.items():
            if path.name == "properties.jsonl":
                # A nested run supersedes the complete legacy combination;
                # do not silently mix molecules from two runs.
                grouped[key] = file_rows
            else:
                grouped[key].update(file_rows)
    if not grouped:
        raise ValueError(f"No reference-available rows found under {results_dir}")
    return {key: list(rows.values()) for key, rows in grouped.items()}


def transformed_pairs(
    rows: Iterable[dict[str, Any]],
    prediction_key: str,
    reference_key: str,
    prediction_location: str,
    transform: str,
) -> tuple[np.ndarray, np.ndarray]:
    prediction: list[float] = []
    reference: list[float] = []
    for row in rows:
        try:
            predicted = float(
                row[prediction_key]
                if prediction_location == "top"
                else row["prediction"][prediction_key]
            )
            if reference_key == "constant_one":
                target = 1.0
            elif reference_key == "constant_zero":
                target = 0.0
            else:
                target = float(row["reference"][reference_key])

            if transform == "energy":
                natm = int(row["natm"])
                if natm <= 0:
                    continue
                factor = HARTREE_TO_MEV / natm
            elif transform == "orbital":
                factor = HARTREE_TO_MEV
            elif transform == "dipole":
                factor = AU_DIPOLE_TO_DEBYE
            else:
                factor = 1.0
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        predicted *= factor
        target *= factor
        if math.isfinite(predicted) and math.isfinite(target):
            prediction.append(predicted)
            reference.append(target)
    return np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float)


def summarize(
    prediction: np.ndarray, reference: np.ndarray
) -> dict[str, float | int | None]:
    if prediction.size != reference.size or prediction.size == 0:
        return {"n": int(prediction.size), "mae": None, "r2": None}
    residual = prediction - reference
    denominator = float(np.sum((reference - reference.mean()) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0.0 else None
    return {
        "n": int(prediction.size),
        "mae": float(np.mean(np.abs(residual))),
        "r2": r2,
    }


def build_metrics(
    grouped_rows: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for (dataset, basis, method), rows in sorted(grouped_rows.items()):
        for (
            property_name,
            display_name,
            unit,
            prediction_location,
            reference_key,
            transform,
            supported_methods,
        ) in PROPERTY_SPECS:
            if method not in supported_methods:
                continue
            prediction, reference = transformed_pairs(
                rows,
                property_name,
                reference_key,
                prediction_location,
                transform,
            )
            metrics.append(
                {
                    "dataset": dataset,
                    "basis": basis,
                    "method": method,
                    "property": property_name,
                    "display_name": display_name,
                    "unit": unit,
                    **summarize(prediction, reference),
                }
            )
    return metrics


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("dataset", "basis", "method", "property", "unit", "n", "mae", "r2")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 5) -> str:
    if value is None or value == "" or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}g}"


def ordered_values(values: set[str], preferred: tuple[str, ...]) -> list[str]:
    return [value for value in preferred if value in values] + sorted(
        values - set(preferred)
    )


def table_lines(
    rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]],
    dataset: str,
    bases: list[str],
    metric: str,
) -> list[str]:
    first_header = ["Property"]
    second_header = [""]
    alignment = [":--"]
    for basis in bases:
        first_header.extend([BASIS_LABELS.get(basis, basis), ""])
        second_header.extend([METHOD_LABELS[method] for method in METHOD_ORDER])
        alignment.extend(["--:", "--:"])
    lines = [
        "| " + " | ".join(first_header) + " |",
        "| " + " | ".join(alignment) + " |",
        "| " + " | ".join(second_header) + " |",
    ]
    for property_name, display_name, *_rest in PROPERTY_SPECS:
        values = [display_name]
        for basis in bases:
            for method in METHOD_ORDER:
                row = rows_by_key.get((dataset, basis, method, property_name))
                values.append(fmt(row[metric]) if row else "—")
        lines.append("| " + " | ".join(values) + " |")
    return lines


def sample_size_text(
    rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]],
    dataset: str,
    bases: list[str],
) -> str:
    entries: list[str] = []
    for basis in bases:
        for method in METHOD_ORDER:
            row = rows_by_key.get((dataset, basis, method, "total_energy"))
            if row:
                entries.append(
                    f"{BASIS_LABELS.get(basis, basis)} {METHOD_LABELS[method]} "
                    f"n={int(row['n']):,}"
                )
    return (
        "Samples used (all available rows per combination): " + "; ".join(entries) + "."
    )


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_key = {
        (row["dataset"], row["basis"], row["method"], row["property"]): row
        for row in rows
    }
    datasets = ordered_values({row["dataset"] for row in rows}, ("qm9", "vqm24"))
    observed_bases = {row["basis"] for row in rows}
    # Always show the three requested bases, even while some runs are incomplete.
    bases = list(BASIS_ORDER) + sorted(observed_bases - set(BASIS_ORDER))

    lines = [
        "# Property accuracy tables",
        "",
        "Energy quantities are evaluated per atom. Their MAEs are reported in meV/atom; HOMO, LUMO, and Gap MAEs are in meV; μ is in Debye. O_occ and δ_FP are dimensionless.",
        "",
        "R² is computed from the corresponding prediction and reference values after per-atom normalization for energy quantities. O_occ and δ_FP have constant ideal references (1 and 0), so their R² values are undefined and shown as —. Harris-energy errors are reported only for AD. Each basis/method combination uses all of its available rows independently, so sample counts should be checked when runs are incomplete.",
    ]
    for dataset in datasets:
        label = DATASET_LABELS.get(dataset, dataset.upper())
        lines.extend(
            [
                "",
                f"## {label}",
                "",
                sample_size_text(rows_by_key, dataset, bases),
                "",
                "### R²",
                "",
            ]
        )
        lines.extend(table_lines(rows_by_key, dataset, bases, "r2"))
        lines.extend(["", "### MAE", ""])
        lines.extend(table_lines(rows_by_key, dataset, bases, "mae"))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_results = script_dir / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=default_results)
    parser.add_argument("--output-dir", type=Path, default=default_results / "analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grouped_rows = load_grouped_rows(args.results_dir)
    metrics = build_metrics(grouped_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "property_metrics.csv"
    markdown_path = args.output_dir / "property_metrics.md"
    write_csv(csv_path, metrics)
    write_markdown(markdown_path, metrics)
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
