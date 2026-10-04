#!/usr/bin/env python3
"""Measure QM9 SCF iteration reduction from saved hybrid density matrices."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import re
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[2]
QM9_PROJECT = REPOSITORY_ROOT / "DeepHartree" / "painn_qm9_l1"
HYBRID_RESULTS_ROOT = (
    REPOSITORY_ROOT
    / "DeepHartree"
    / "scripts"
    / "dm_construction_and_property_calculation"
    / "results"
)
CROSS_BASIS_ROOT = (
    REPOSITORY_ROOT / "pyscf_dataset" / "cross_basis_eval" / "results"
)
DEFAULT_QM9_DATASET = Path(
    str(Path(__file__).resolve().parents[3] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5")
)
SUPPORTED_BASES = ("def2-svp", "def2-tzvp", "def2-qzvp")
CSV_FIELDS = (
    "dataset_id",
    "basis",
    "reference_source",
    "reference_solver",
    "reference_iterations",
    "hybrid_scf_iterations",
    "ric",
    "iteration_reduction",
    "iteration_reduction_percent",
    "comparison",
    "scf_converged",
    "scf_energy_hartree",
    "scf_seconds",
    "dm_electron_count",
    "dm_electron_error",
    "dm_symmetry_error",
    "natm",
    "nao",
    "status",
    "error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run density-fitted GPU4PySCF on the saved QM9 test split using "
            "hybrid density matrices as dm0 and calculate RIC."
        )
    )
    parser.add_argument("--basis", required=True, choices=SUPPORTED_BASES)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--data-split", type=Path)
    parser.add_argument(
        "--hybrid-results-root", type=Path, default=HYBRID_RESULTS_ROOT
    )
    parser.add_argument("--hybrid-density-matrices", type=Path)
    parser.add_argument("--cross-basis-root", type=Path, default=CROSS_BASIS_ROOT)
    parser.add_argument("--reference-summary", type=Path)
    parser.add_argument("--reference-config", type=Path)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-molecules", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    return args


def normalized_basis(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def decode(value: object, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def as_bool(value: object, default: bool = False) -> bool:
    value = decode(value, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        value = os.environ.get("QM9_DATASET_DIR")
        dataset_dir = Path(value) if value else DEFAULT_QM9_DATASET
    data_split = args.data_split or (
        QM9_PROJECT / "training_results" / "data_split.json"
    )
    hybrid_h5 = args.hybrid_density_matrices or (
        args.hybrid_results_root
        / "qm9"
        / "hybrid"
        / args.basis
        / "density_matrices.h5"
    )
    if args.basis == "def2-svp":
        reference_summary = args.reference_summary or dataset_dir / "summary.jsonl"
        reference_config = args.reference_config or dataset_dir / "run_config.json"
        reference_properties = reference_summary
    else:
        reference_dir = args.cross_basis_root / "qm9" / args.basis
        reference_summary = args.reference_summary or reference_dir / "summary.json"
        reference_config = args.reference_config or reference_dir / "run_config.json"
        reference_properties = reference_dir / "properties.jsonl"
    output_dir = args.output_root / "qm9" / args.basis
    paths = {
        "dataset_dir": dataset_dir.expanduser().resolve(),
        "data_split": data_split.expanduser().resolve(),
        "hybrid_h5": hybrid_h5.expanduser().resolve(),
        "reference_summary": reference_summary.expanduser().resolve(),
        "reference_config": reference_config.expanduser().resolve(),
        "reference_properties": reference_properties.expanduser().resolve(),
        "output_dir": output_dir.expanduser().resolve(),
    }
    for key in (
        "dataset_dir",
        "data_split",
        "hybrid_h5",
        "reference_summary",
        "reference_config",
        "reference_properties",
    ):
        if not paths[key].exists():
            raise FileNotFoundError(f"Missing {key}: {paths[key]}")
    return paths


def load_test_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("test_ids")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{path} has no non-empty test_ids list")
    if len(values) != len(set(values)):
        raise ValueError(f"{path} contains duplicate test IDs")
    if any(
        not isinstance(value, str)
        or value.count("::") != 1
        or not all(value.split("::", 1))
        for value in values
    ):
        raise ValueError(f"Malformed test IDs in {path}")
    return values


def shard_path(dataset_dir: Path, shard: str) -> Path:
    for candidate in (dataset_dir / "shards" / shard, dataset_dir / shard):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot find shard {shard!r} under {dataset_dir}")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_scf_settings(config_path: Path, basis: str) -> dict[str, Any]:
    config = load_json(config_path)
    actual_basis = str(config.get("basis", ""))
    if normalized_basis(actual_basis) != normalized_basis(basis):
        raise ValueError(
            f"Reference basis mismatch: {actual_basis!r} != {basis!r}"
        )
    xc = str(config.get("xc", "PBE")).upper()
    grid_level = config.get("grid_level", config.get("grids_level"))
    if grid_level is None:
        raise KeyError(f"No grid_level/grids_level in {config_path}")
    conv_tol = float(config.get("conv_tol", 1.0e-9))
    max_cycle = int(config.get("max_cycle", 100))
    if conv_tol <= 0.0 or max_cycle <= 0 or int(grid_level) < 0:
        raise ValueError(f"Invalid SCF settings in {config_path}")
    auxbasis = config.get("auxbasis")
    if auxbasis is not None and not str(auxbasis).strip():
        auxbasis = None
    if config.get("density_fitting") is False:
        raise ValueError("Cross-basis reference did not use density fitting")
    return {
        "basis": basis,
        "xc": xc,
        "grid_level": int(grid_level),
        "conv_tol": conv_tol,
        "max_cycle": max_cycle,
        "auxbasis": None if auxbasis is None else str(auxbasis),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def reference_uses_newton(record: dict[str, Any]) -> bool:
    solver = str(record.get("scf_solver", "")).lower()
    repair = str(record.get("repair_method", "")).lower()
    return "newton" in solver or "soscf" in solver or "newton" in repair or "soscf" in repair


def reference_iterations(record: dict[str, Any]) -> int | None:
    for key in ("scf_cycles", "niter", "scf_iterations", "iterations", "cycles"):
        value = record.get(key)
        if value is not None:
            count = int(value)
            return count if count > 0 else None
    return None


def load_reference_records(
    paths: dict[str, Path], basis: str, test_ids: list[str]
) -> tuple[dict[str, dict[str, Any]], str]:
    if basis == "def2-svp":
        rows = read_jsonl(paths["reference_summary"])
        source = "qm9_source_summary"
    else:
        summary = load_json(paths["reference_summary"])
        if not bool(summary.get("complete")):
            raise ValueError(f"Incomplete cross-basis reference: {paths['reference_summary']}")
        rows = read_jsonl(paths["reference_properties"])
        source = "cross_basis_eval"

    by_full: dict[str, dict[str, Any]] = {}
    by_molecule: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        identifier = row.get("source_dataset_id", row.get("dataset_id"))
        if not isinstance(identifier, str) or not identifier:
            continue
        if "::" in identifier:
            if identifier in by_full:
                raise ValueError(f"Duplicate reference ID {identifier!r}")
            by_full[identifier] = row
        molecule_id = identifier.split("::", 1)[-1]
        by_molecule.setdefault(molecule_id, []).append(row)

    resolved: dict[str, dict[str, Any]] = {}
    for dataset_id in test_ids:
        row = by_full.get(dataset_id)
        if row is None:
            matches = by_molecule.get(dataset_id.split("::", 1)[1], [])
            if len(matches) != 1:
                raise KeyError(f"Cannot uniquely match reference record for {dataset_id}")
            row = matches[0]
        count = reference_iterations(row)
        if count is None:
            raise ValueError(f"Missing positive reference SCF cycles for {dataset_id}")
        resolved[dataset_id] = row
    return resolved, source


def index_hybrid_groups(path: Path, basis: str) -> dict[str, str]:
    import h5py

    index: dict[str, str] = {}
    with h5py.File(path, "r") as handle:
        if "molecules" not in handle:
            raise KeyError(f"No /molecules group in {path}")
        for key, group in handle["molecules"].items():
            dataset_id = str(decode(group.attrs.get("dataset_id"), ""))
            if not dataset_id or "dm" not in group:
                continue
            if dataset_id in index:
                raise ValueError(f"Duplicate hybrid density matrix for {dataset_id}")
            stored_basis = str(decode(group.attrs.get("basis"), ""))
            method = str(decode(group.attrs.get("method"), ""))
            if normalized_basis(stored_basis) != normalized_basis(basis):
                raise ValueError(
                    f"Hybrid DM basis mismatch for {dataset_id}: {stored_basis!r}"
                )
            if method != "hybrid":
                raise ValueError(
                    f"Hybrid DM method mismatch for {dataset_id}: {method!r}"
                )
            index[dataset_id] = key
    return index


def source_value(
    group: Any, handle: Any, config: dict[str, Any], key: str, default: Any
) -> Any:
    return decode(group.attrs.get(key, handle.attrs.get(key, config.get(key, default))), default)


def iter_molecules(
    dataset_dir: Path,
    dataset_ids: Iterable[str],
    basis: str,
) -> Iterator[tuple[str, Any]]:
    import h5py
    from pyscf import gto

    config_path = dataset_dir / "run_config.json"
    config = load_json(config_path) if config_path.is_file() else {}
    with ExitStack() as stack:
        handles: dict[str, Any] = {}
        for dataset_id in dataset_ids:
            shard, molecule_id = dataset_id.split("::", 1)
            if shard not in handles:
                handles[shard] = stack.enter_context(
                    h5py.File(shard_path(dataset_dir, shard), "r")
                )
            handle = handles[shard]
            group = handle["molecules"][molecule_id]
            symbols = [str(decode(value)) for value in group["symbols"][...]]
            coords = np.asarray(group["coords"][...], dtype=np.float64)
            charge = int(source_value(group, handle, config, "charge", 0))
            spin = int(source_value(group, handle, config, "spin", 0))
            unit = str(source_value(group, handle, config, "unit", "Angstrom"))
            cartesian = as_bool(
                group.attrs.get(
                    "cartesian",
                    group.attrs.get(
                        "cart", handle.attrs.get("cartesian", config.get("cartesian", False))
                    ),
                )
            )
            atom = "\n".join(
                f"{symbol} {xyz[0]:.15g} {xyz[1]:.15g} {xyz[2]:.15g}"
                for symbol, xyz in zip(symbols, coords)
            )
            mol = gto.M(
                atom=atom,
                basis=basis,
                charge=charge,
                spin=spin,
                unit=unit,
                cart=cartesian,
                verbose=0,
            )
            if charge != 0 or spin != 0 or mol.nelectron % 2:
                raise ValueError(
                    f"QM9 RKS requires neutral closed shell: {dataset_id}, "
                    f"charge={charge}, spin={spin}"
                )
            yield dataset_id, mol


def track_scf_cycles(mf: Any) -> dict[str, int]:
    cycle_box = {"count": 0}
    previous = getattr(mf, "callback", None)

    def callback(environment: dict[str, Any]) -> None:
        cycle = environment.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            cycle_box["count"] = max(cycle_box["count"], int(cycle) + 1)
        else:
            cycle_box["count"] += 1
        if previous is not None:
            previous(environment)

    mf.callback = callback
    return cycle_box


def scf_cycles(mf: Any, cycle_box: dict[str, int]) -> int:
    tracked = cycle_box["count"]
    if tracked:
        return tracked
    for name in ("cycles", "cycle", "niter"):
        value = getattr(mf, name, None)
        if value is not None:
            return int(value)
    return 0


def run_scf(
    mol: Any,
    dm0: np.ndarray,
    settings: dict[str, Any],
    cp: Any,
) -> tuple[bool, int, float, float]:
    from gpu4pyscf.dft import rks

    mf = rks.RKS(mol, xc=settings["xc"])
    auxbasis = settings["auxbasis"]
    mf = mf.density_fit() if auxbasis is None else mf.density_fit(auxbasis=auxbasis)
    mf.grids.level = settings["grid_level"]
    mf.conv_tol = settings["conv_tol"]
    mf.max_cycle = settings["max_cycle"]
    cycle_box = track_scf_cycles(mf)
    started = time.perf_counter()
    energy = mf.kernel(dm0=cp.asarray(dm0))
    cp.cuda.get_current_stream().synchronize()
    elapsed = time.perf_counter() - started
    if hasattr(energy, "get"):
        energy = energy.get()
    return bool(mf.converged), scf_cycles(mf, cycle_box), float(energy), elapsed


def prepare_csv(path: Path, resume: bool, overwrite: bool) -> set[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        if resume:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if tuple(reader.fieldnames or ()) != CSV_FIELDS:
                    raise ValueError(f"CSV schema mismatch: {path}")
                rows = list(reader)
                ids = [row["dataset_id"] for row in rows]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate IDs in {path}")
            retained = [
                row
                for row in rows
                if row["status"] == "ok" and row["scf_converged"] == "True"
            ]
            if len(retained) != len(rows):
                temporary = path.with_suffix(path.suffix + ".tmp")
                with temporary.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                    writer.writeheader()
                    writer.writerows(retained)
                    handle.flush()
                    os.fsync(handle.fileno())
                temporary.replace(path)
            return {row["dataset_id"] for row in retained}
        if not overwrite:
            raise FileExistsError(f"Output exists: {path}; use --resume or --overwrite")
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
    return set()


def append_csv(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def summarize(path: Path, expected: int) -> dict[str, Any]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ok = [row for row in rows if row["status"] == "ok"]
    converged = [row for row in ok if row["scf_converged"] == "True"]
    comparable = [row for row in ok if row["comparison"] == "ric"]
    summary: dict[str, Any] = {
        "processed_molecules": len(rows),
        "completed_molecules": len(converged),
        "expected_molecules": expected,
        "complete": len(converged) == expected,
        "successful_runs": len(ok),
        "converged_runs": len(converged),
        "execution_errors": len(rows) - len(ok),
        "scf_nonconverged": len(ok) - len(converged),
        "ric_comparable": len(comparable),
        "reference_newton_excluded": sum(
            row["comparison"] == "reference_newton" for row in ok
        ),
    }
    if converged:
        iterations = np.asarray(
            [int(row["hybrid_scf_iterations"]) for row in converged], dtype=float
        )
        summary["mean_hybrid_scf_iterations"] = float(iterations.mean())
        summary["median_hybrid_scf_iterations"] = float(np.median(iterations))
    if comparable:
        rics = np.asarray([float(row["ric"]) for row in comparable], dtype=float)
        summary.update(
            {
                "mean_ric": float(rics.mean()),
                "median_ric": float(np.median(rics)),
                "fraction_ric_below_one": float(np.mean(rics < 1.0)),
                "mean_iteration_reduction_percent": float(
                    np.mean([float(row["iteration_reduction_percent"]) for row in comparable])
                ),
            }
        )
    return summary


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    test_ids = load_test_ids(paths["data_split"])
    settings = load_scf_settings(paths["reference_config"], args.basis)
    references, reference_source = load_reference_records(paths, args.basis, test_ids)
    hybrid_index = index_hybrid_groups(paths["hybrid_h5"], args.basis)
    missing_hybrid = [dataset_id for dataset_id in test_ids if dataset_id not in hybrid_index]
    if missing_hybrid:
        raise KeyError(
            f"Hybrid HDF5 misses {len(missing_hybrid)} QM9 test IDs; "
            f"first: {missing_hybrid[0]}"
        )

    import h5py
    import torch
    import cupy as cp

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU4PySCF evaluation requires a CUDA device")
    device_index = int(device.index or 0)
    torch.cuda.set_device(device_index)
    cp.cuda.Device(device_index).use()

    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scf_iterations.csv"
    summary_path = output_dir / "summary.json"
    config_path = output_dir / "run_config.json"
    if args.overwrite:
        summary_path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)
    completed = prepare_csv(csv_path, args.resume, args.overwrite)
    extras = completed - set(test_ids)
    if extras:
        raise ValueError(f"Existing CSV contains IDs outside the QM9 test split: {next(iter(extras))}")

    configuration = {
        "dataset": "qm9",
        "basis": args.basis,
        "initial_guess": "saved_hybrid_density_matrix",
        "ric_definition": "hybrid_scf_iterations/reference_scf_iterations",
        "scf_settings": settings,
        "device": str(device),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": sha256(paths["data_split"]),
        "dataset_dir": str(paths["dataset_dir"]),
        "hybrid_density_matrices": file_identity(paths["hybrid_h5"]),
        "reference_source": reference_source,
        "reference_config": file_identity(paths["reference_config"]),
        "reference_records": file_identity(paths["reference_properties"]),
        "python_version": platform.python_version(),
    }
    if args.resume and config_path.is_file():
        previous = load_json(config_path)
        identity = (
            "dataset", "basis", "initial_guess", "ric_definition",
            "scf_settings", "data_split_sha256", "dataset_dir",
            "hybrid_density_matrices", "reference_source",
            "reference_config", "reference_records",
        )
        changed = [key for key in identity if previous.get(key) != configuration.get(key)]
        if changed:
            raise ValueError(f"Cannot resume because configuration changed: {changed}")
    config_path.write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    pending = [dataset_id for dataset_id in test_ids if dataset_id not in completed]
    if args.max_molecules is not None:
        pending = pending[: args.max_molecules]
    print(
        f"QM9 {args.basis}: {len(test_ids)} test molecules, "
        f"{len(completed)} completed, {len(pending)} scheduled",
        flush=True,
    )
    print(
        f"Hybrid DM: {paths['hybrid_h5']}\nReference: {reference_source}",
        flush=True,
    )

    failures = 0
    with h5py.File(paths["hybrid_h5"], "r") as hybrid_handle:
        groups = hybrid_handle["molecules"]
        for sequence, (dataset_id, mol) in enumerate(
            iter_molecules(paths["dataset_dir"], pending, args.basis), start=1
        ):
            reference = references[dataset_id]
            reference_count = int(reference_iterations(reference))
            reference_newton = reference_uses_newton(reference)
            row = {name: "" for name in CSV_FIELDS}
            row.update(
                {
                    "dataset_id": dataset_id,
                    "basis": args.basis,
                    "reference_source": reference_source,
                    "reference_solver": "newton" if reference_newton else "standard",
                    "reference_iterations": reference_count,
                    "natm": int(mol.natm),
                    "nao": int(mol.nao_nr()),
                    "status": "error",
                }
            )
            try:
                dm0 = np.asarray(groups[hybrid_index[dataset_id]]["dm"][...], dtype=np.float64)
                expected_shape = (mol.nao_nr(), mol.nao_nr())
                if dm0.shape != expected_shape:
                    raise ValueError(f"Hybrid DM shape {dm0.shape} != {expected_shape}")
                if not np.all(np.isfinite(dm0)):
                    raise FloatingPointError("Hybrid DM contains NaN or infinity")
                symmetry_error = float(np.max(np.abs(dm0 - dm0.T)))
                if symmetry_error > 1.0e-8:
                    raise ValueError(f"Hybrid DM is asymmetric: {symmetry_error:.3e}")
                overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
                electron_count = float(np.einsum("ij,ji->", dm0, overlap).real)
                electron_error = electron_count - float(mol.nelectron)
                converged, cycles, energy, elapsed = run_scf(mol, dm0, settings, cp)
                if not converged:
                    comparison = "hybrid_scf_failed"
                elif reference_newton:
                    comparison = "reference_newton"
                else:
                    comparison = "ric"
                    ric = cycles / reference_count
                    row.update(
                        {
                            "ric": f"{ric:.16g}",
                            "iteration_reduction": reference_count - cycles,
                            "iteration_reduction_percent": f"{100.0 * (1.0 - ric):.16g}",
                        }
                    )
                row.update(
                    {
                        "hybrid_scf_iterations": cycles,
                        "comparison": comparison,
                        "scf_converged": str(converged),
                        "scf_energy_hartree": f"{energy:.16g}",
                        "scf_seconds": f"{elapsed:.6f}",
                        "dm_electron_count": f"{electron_count:.16g}",
                        "dm_electron_error": f"{electron_error:.16g}",
                        "dm_symmetry_error": f"{symmetry_error:.16g}",
                        "status": "ok",
                    }
                )
                print(
                    f"[{len(completed)+sequence}/{len(test_ids)}] {dataset_id}: "
                    f"hybrid={cycles}, reference={reference_count}, "
                    f"RIC={row['ric'] or 'N/A'}, converged={converged}",
                    flush=True,
                )
            except Exception as error:
                failures += 1
                row["error"] = (
                    f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
                ).replace("\n", " | ")
                print(
                    f"[{len(completed)+sequence}/{len(test_ids)}] {dataset_id}: "
                    f"ERROR {type(error).__name__}: {error}",
                    flush=True,
                )
                if args.fail_fast:
                    append_csv(csv_path, row)
                    raise
            finally:
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                torch.cuda.empty_cache()
            append_csv(csv_path, row)

    summary = summarize(csv_path, len(test_ids))
    summary["configuration"] = configuration
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Results: {output_dir}", flush=True)
    print(
        f"SCF converged: {summary['converged_runs']}/{summary['successful_runs']}; "
        f"RIC comparable: {summary['ric_comparable']}",
        flush=True,
    )
    if "mean_ric" in summary:
        print(f"Mean RIC: {summary['mean_ric']:.6f}", flush=True)
    return 1 if failures or summary["scf_nonconverged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
