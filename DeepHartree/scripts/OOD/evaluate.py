#!/usr/bin/env python3
"""Evaluate the new QM9 PaiNN model on the selected OE62 OOD molecules."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from archive_io import build_molecule, iter_archive_records
from electronic_structure import (
    AU_DIPOLE_TO_DEBYE,
    HARTREE_TO_EV,
    build_one_shot_density_matrix,
    density_matrix_properties,
    dipole_from_partial_charges,
    ensure_finite_mapping,
    fixed_point_density_error,
)
from model_fields import (
    load_fixed_parameters,
    load_model,
    predict_fields,
    resolve_device,
)
from painn_model import DEFAULT_GRID_RADIAL_EPSILON_BOHR


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
DEEPHARTREE_DIR = SCRIPTS_DIR.parent
REPOSITORY_ROOT = DEEPHARTREE_DIR.parent
QM9_PROJECT = DEEPHARTREE_DIR / "painn_qm9_l1"
DEFAULT_CHECKPOINT = QM9_PROJECT / "training_results" / "best_model.pth"
DEFAULT_FIXED_PARAMETERS = QM9_PROJECT / "core_density_fitting"
DEFAULT_REFERENCE = (
    SCRIPTS_DIR / "ref_properties" / "oe62_hcnof_1000_reference_esprops.jsonl"
)
DEFAULT_OE62_ARCHIVE = (
    REPOSITORY_ROOT
    / "pyscf_dataset"
    / "oe62"
    / "raw"
    / "OE62_mediatum_download.zip"
)
GRID_LEVEL = 3
BASIS = "def2-svp"
XC = "PBE"
RESULT_SCHEMA_VERSION = 3
MAX_QM9_ATOMS = 29
DEFAULT_MODEL_CHUNK_SIZE = 1000
ENERGY_KEYS = ("energy", "E_kin", "E_ne", "E_J", "E_xc")
OPTIONAL_KEYS = ("homo", "lumo", "homo_lumo_gap", "dipole_magnitude")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use the new painn_qm9_l1 model to calculate one-shot electronic "
            "properties for the OE62 H/C/N/O/F OOD subset."
        )
    )
    parser.add_argument(
        "--oe62-archive",
        type=Path,
        help=(
            "Original OE62_mediatum_download.zip. Defaults to OE62_ARCHIVE, "
            "then the repository's pyscf_dataset/oe62/raw copy."
        ),
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--fixed-parameter-dir", type=Path, default=DEFAULT_FIXED_PARAMETERS
    )
    parser.add_argument(
        "--ad-radial-epsilon",
        type=float,
        default=DEFAULT_GRID_RADIAL_EPSILON_BOHR,
        help=(
            "Soft radial norm in Bohr for stable third-order automatic "
            "differentiation near nuclei (default: 0.03)"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_MODEL_CHUNK_SIZE,
        help=(
            "Model grid points per inference chunk (default: 1000); CUDA OOM "
            "retries automatically reduce it."
        ),
    )
    parser.add_argument("--ao-chunk-size", type=int, default=10000)
    parser.add_argument("--max-molecules", type=int)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.ad_radial_epsilon <= 0.0:
        parser.error("--ad-radial-epsilon must be positive")
    if args.chunk_size < 0:
        parser.error("--chunk-size must be non-negative")
    if args.ao_chunk_size <= 0:
        parser.error("--ao-chunk-size must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if args.oe62_archive is None:
        value = os.environ.get("OE62_ARCHIVE")
        args.oe62_archive = Path(value) if value else DEFAULT_OE62_ARCHIVE
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_reference(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                dataset_id = row["dataset_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(f"Invalid JSONL row at {path}:{line_number}") from error
            if row.get("status", "ok") != "ok":
                continue
            if not isinstance(dataset_id, str) or dataset_id.count("::") != 1:
                raise ValueError(f"Malformed dataset_id at {path}:{line_number}")
            if dataset_id in references:
                raise ValueError(f"Duplicate reference molecule: {dataset_id}")
            shard, molecule_id = dataset_id.split("::", 1)
            if row.get("shard", shard) != shard or row.get("mol_id", molecule_id) != molecule_id:
                raise ValueError(f"Reference ID metadata mismatch: {dataset_id}")
            expected = {
                "basis": BASIS,
                "xc": XC,
                "grids_level": GRID_LEVEL,
            }
            mismatches = {
                key: (row.get(key), value)
                for key, value in expected.items()
                if str(row.get(key)).lower() != str(value).lower()
            }
            if mismatches:
                raise ValueError(f"Reference configuration mismatch for {dataset_id}: {mismatches}")
            missing = [key for key in ENERGY_KEYS if key not in row]
            if missing:
                raise KeyError(f"Reference {dataset_id} is missing {missing}")
            if int(row.get("natm", 0)) <= MAX_QM9_ATOMS:
                raise ValueError(
                    f"{dataset_id} is not size-OOD: natm={row.get('natm')} "
                    f"must exceed {MAX_QM9_ATOMS}"
                )
            numeric = [float(row[key]) for key in ENERGY_KEYS]
            if not np.isfinite(numeric).all():
                raise ValueError(f"Non-finite reference values for {dataset_id}")
            references[dataset_id] = row
            selected.append(
                {"dataset_id": dataset_id, "shard": shard, "mol_id": molecule_id}
            )
    if not selected:
        raise ValueError(f"No successful reference records in {path}")
    return selected, references


def completed_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                dataset_id = row["dataset_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(f"Invalid result row at {path}:{line_number}") from error
            if dataset_id in records:
                raise ValueError(f"Duplicate result molecule: {dataset_id}")
            records[dataset_id] = row
    return records


def make_grid(mol: Any) -> tuple[np.ndarray, np.ndarray]:
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = GRID_LEVEL
    grids.build()
    return (
        np.asarray(grids.coords, dtype=np.float64),
        np.asarray(grids.weights, dtype=np.float64),
    )


def scalar_error(prediction: float, reference: float) -> dict[str, float]:
    signed = float(prediction - reference)
    return {"signed_error": signed, "absolute_error": abs(signed)}


def evaluate_one(
    record: dict[str, Any],
    reference: dict[str, Any],
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
    chunk_size: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    if record["charge"] != 0 or record["spin"] != 0:
        raise ValueError(
            f"QM9 OOD evaluation requires neutral closed-shell molecules: "
            f"{record['dataset_id']} has charge={record['charge']}, spin={record['spin']}"
        )
    if str(record["basis"]).lower().replace("-", "") != "def2svp":
        raise ValueError(f"Dataset basis is not def2-SVP: {record['dataset_id']}")
    mol = build_molecule(record, BASIS)
    if mol.natm <= MAX_QM9_ATOMS:
        raise ValueError(
            f"{record['dataset_id']} is not size-OOD: natm={mol.natm} "
            f"must exceed {MAX_QM9_ATOMS}"
        )
    if "symbols" in reference and tuple(reference["symbols"]) != record["symbols"]:
        raise ValueError(f"Reference symbols mismatch for {record['dataset_id']}")
    if int(reference.get("natm", mol.natm)) != mol.natm:
        raise ValueError(f"Reference natm mismatch for {record['dataset_id']}")

    grid_coords, grid_weights = make_grid(mol)
    density, gradient, hartree, atom_electrons = predict_fields(
        model,
        mol,
        grid_coords,
        device,
        chunk_size,
        args.ad_radial_epsilon,
    )
    one_shot = build_one_shot_density_matrix(
        mol,
        grid_coords,
        grid_weights,
        density,
        gradient,
        hartree,
        XC,
        args.ao_chunk_size,
    )
    dm = one_shot["density_matrix"]
    properties = density_matrix_properties(
        mol,
        dm,
        XC,
        GRID_LEVEL,
        orbital_energies=one_shot["orbital_energies"],
    )
    partial_charges, dipole = dipole_from_partial_charges(mol, atom_electrons)
    properties.update(
        {
            "harris_energy": float(one_shot["harris_energy"]),
            "dipole": dipole.tolist(),
            "dipole_magnitude": float(np.linalg.norm(dipole)),
            "partial_charges": partial_charges.tolist(),
            "partial_charge_sum": float(partial_charges.sum()),
        }
    )
    delta_fp = fixed_point_density_error(
        mol,
        grid_coords,
        grid_weights,
        density,
        dm,
        args.ao_chunk_size,
    )
    prediction = {
        "energy": properties["total_energy"],
        "E_kin": properties["E_kin"],
        "E_ne": properties["E_ne"],
        "E_J": properties["E_J"],
        "E_xc": properties["E_xc"],
        "E_nn": properties["E_nn"],
        "homo": properties["homo"],
        "lumo": properties["lumo"],
        "homo_lumo_gap": properties["gap"],
        "harris_energy": properties["harris_energy"],
        "dipole": properties["dipole"],
        "dipole_magnitude": properties["dipole_magnitude"],
        "partial_charges": properties["partial_charges"],
        "partial_charge_sum": properties["partial_charge_sum"],
        "electron_count": properties["electron_count"],
        "dm_symmetry_error": properties["dm_symmetry_error"],
        "delta_FP": float(delta_fp),
    }
    errors = {
        key: scalar_error(prediction[key], float(reference[key]))
        for key in ENERGY_KEYS
    }
    errors["harris_energy"] = scalar_error(
        prediction["harris_energy"], float(reference["energy"])
    )
    for key in OPTIONAL_KEYS:
        if reference.get(key) is not None:
            errors[key] = scalar_error(prediction[key], float(reference[key]))

    result = {
        "status": "ok",
        "method": "new_qm9_painn_one_shot_density_matrix",
        "dataset_id": record["dataset_id"],
        "shard": record["shard"],
        "mol_id": record["mol_id"],
        "geometry_source": "original_oe62_archive",
        "archive_member": record["archive_member"],
        "archive_row": record["archive_row"],
        "archive_index": record["archive_index"],
        "natm": int(mol.natm),
        "symbols": list(record["symbols"]),
        "basis": BASIS,
        "xc": XC,
        "grids_level": GRID_LEVEL,
        "density_method": "ad",
        "ad_dtype": "float32",
        "ad_radial_epsilon_bohr": args.ad_radial_epsilon,
        **prediction,
        "reference": {key: reference.get(key) for key in (*ENERGY_KEYS, *OPTIONAL_KEYS)},
        "errors": errors,
        "elapsed_seconds": time.perf_counter() - started,
    }
    ensure_finite_mapping(result, record["dataset_id"])
    return result


def summarize(records: Iterable[dict[str, Any]], expected: int) -> dict[str, Any]:
    records = list(records)
    summary: dict[str, Any] = {
        "completed_molecules": len(records),
        "expected_molecules": expected,
        "complete": len(records) == expected,
        "mae": {},
    }
    keys = (*ENERGY_KEYS, "harris_energy", *OPTIONAL_KEYS)
    for key in keys:
        values = [
            row["errors"][key]["absolute_error"]
            for row in records
            if key in row["errors"]
        ]
        if not values:
            continue
        mae = float(np.mean(values))
        entry: dict[str, Any] = {"mae": mae, "count": len(values)}
        if key == "dipole_magnitude":
            entry.update(unit="atomic_unit", mae_debye=mae * AU_DIPOLE_TO_DEBYE)
        else:
            entry.update(unit="hartree", mae_eV=mae * HARTREE_TO_EV)
        summary["mae"][key] = entry
    per_atom = [
        row["errors"]["energy"]["absolute_error"] / row["natm"]
        for row in records
    ]
    if per_atom:
        mae = float(np.mean(per_atom))
        summary["total_energy_mae_per_atom"] = {
            "mae": mae,
            "unit": "hartree_per_atom",
            "mae_meV_per_atom": mae * HARTREE_TO_EV * 1000.0,
        }
    return summary


def main() -> int:
    args = parse_args()
    oe62_archive = args.oe62_archive.expanduser().resolve()
    reference_path = args.reference.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    fixed_dir = args.fixed_parameter_dir.expanduser().resolve()
    for label, path in (
        ("original OE62 archive", oe62_archive),
        ("reference JSONL", reference_path),
        ("QM9 checkpoint", checkpoint),
        ("QM9 fixed parameters", fixed_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    selected, references = load_reference(reference_path)
    if args.max_molecules is not None:
        selected = selected[: args.max_molecules]
    selected_ids = [item["dataset_id"] for item in selected]
    output_dir = args.output_root.expanduser().resolve() / "ad"
    output_dir.mkdir(parents=True, exist_ok=True)
    properties_path = output_dir / "properties.jsonl"
    errors_path = output_dir / "errors.jsonl"
    summary_path = output_dir / "summary.json"
    config_path = output_dir / "run_config.json"
    outputs = (properties_path, errors_path, summary_path, config_path)
    if args.overwrite:
        for path in outputs:
            path.unlink(missing_ok=True)
    elif any(path.exists() for path in outputs) and not args.resume:
        raise FileExistsError(
            f"Outputs already exist under {output_dir}; use --resume or --overwrite"
        )

    fixed_hashes = {
        path.name: sha256(path)
        for path in sorted(fixed_dir.glob("gaussian_params_*.json"))
    }
    chunk_size = args.chunk_size or DEFAULT_MODEL_CHUNK_SIZE
    configuration = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "model_project": "painn_qm9_l1",
        "dataset": "oe62_hcnof_ood",
        "method": "ad",
        "ad_dtype": "float32",
        "ad_radial_epsilon_bohr": args.ad_radial_epsilon,
        "basis": BASIS,
        "xc": XC,
        "grid_level": GRID_LEVEL,
        "density_fitting": True,
        "oe62_archive": str(oe62_archive),
        "oe62_archive_sha256": sha256(oe62_archive),
        "reference": str(reference_path),
        "reference_sha256": sha256(reference_path),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "fixed_parameter_dir": str(fixed_dir),
        "fixed_parameter_sha256": fixed_hashes,
        "device": args.device,
        "chunk_size": chunk_size,
        "ao_chunk_size": args.ao_chunk_size,
        "selected_count": len(selected),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    identity = (
        "result_schema_version", "model_project", "dataset", "method",
        "ad_dtype", "ad_radial_epsilon_bohr", "basis", "xc", "grid_level", "density_fitting",
        "oe62_archive_sha256", "reference_sha256", "checkpoint_sha256",
        "fixed_parameter_sha256", "ao_chunk_size", "selected_count",
    )
    if args.resume and config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        changed = [key for key in identity if previous.get(key) != configuration.get(key)]
        if changed:
            raise ValueError(f"Cannot resume because configuration changed: {changed}")
        chunk_history = list(previous.get("chunk_size_history", []))
        previous_chunk = previous.get("chunk_size")
        if previous_chunk is not None and previous_chunk not in chunk_history:
            chunk_history.append(previous_chunk)
        if chunk_size not in chunk_history:
            chunk_history.append(chunk_size)
        configuration["chunk_size_history"] = chunk_history
        write_json(config_path, configuration)
    else:
        write_json(config_path, configuration)

    completed = completed_records(properties_path)
    unexpected = set(completed) - set(selected_ids)
    if unexpected:
        raise ValueError(f"Result file contains IDs outside this run: {sorted(unexpected)[:1]}")
    pending_ids = set(selected_ids) - set(completed)
    pending_selection = [
        item for item in selected if item["dataset_id"] in pending_ids
    ]
    device = resolve_device(args.device)
    print(
        f"OE62 OOD: {len(selected)} selected, {len(completed)} completed, "
        f"{len(pending_selection)} pending",
        flush=True,
    )
    print(f"New QM9 checkpoint: {checkpoint}", flush=True)
    print(
        f"Density method: AD (float32), radial epsilon="
        f"{args.ad_radial_epsilon:g} Bohr",
        flush=True,
    )
    model = None
    if pending_selection:
        fixed_parameters = load_fixed_parameters(fixed_dir)
        model = load_model(checkpoint, fixed_parameters, device)

    failures = 0
    for index, record in enumerate(
        iter_archive_records(oe62_archive, pending_selection), start=1
    ):
        print(f"[{index}/{len(pending_selection)}] {record['dataset_id']}", flush=True)
        try:
            result = evaluate_one(
                record,
                references[record["dataset_id"]],
                model,
                device,
                args,
                chunk_size,
            )
            append_jsonl(properties_path, result)
            completed[record["dataset_id"]] = result
            print(
                f"  E={result['energy']:.10f} Ha, "
                f"|dE|/atom={result['errors']['energy']['absolute_error'] / result['natm'] * HARTREE_TO_EV * 1000:.4f} meV",
                flush=True,
            )
        except Exception as error:
            failures += 1
            append_jsonl(
                errors_path,
                {
                    "dataset_id": record["dataset_id"],
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
            print(f"  ERROR {type(error).__name__}: {error}", flush=True)
            if args.fail_fast:
                raise

    ordered = [completed[value] for value in selected_ids if value in completed]
    summary = summarize(ordered, len(selected_ids))
    summary["failed_in_this_run"] = failures
    write_json(summary_path, summary)
    print(f"Results: {output_dir}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
