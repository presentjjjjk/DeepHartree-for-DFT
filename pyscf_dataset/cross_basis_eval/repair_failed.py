#!/usr/bin/env python3
"""Repair non-converged cross-basis SCF calculations with Newton SCF.

The original generator does not persist a density matrix when conventional SCF
fails.  For those legacy failures this script repeats the same conventional SCF
to reconstruct its terminal density matrix in memory, then passes that matrix to
PySCF/GPU4PySCF's second-order Newton solver.  Only converged Newton results are
written to the normal reference files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

import generate_reference as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild terminal density matrices for failed cross-basis SCF "
            "calculations and converge them with the Newton solver."
        )
    )
    parser.add_argument("--dataset", choices=sorted(common.PROJECTS), default="vqm24")
    parser.add_argument(
        "--basis",
        required=True,
        type=str.lower,
        choices=("def2-tzvp", "def2-qzvp"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--backend", choices=("gpu", "cpu"))
    parser.add_argument(
        "--newton-max-cycle",
        type=int,
        default=100,
        help="Maximum Newton macro iterations (default: 100).",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        help="Repair only the first N unresolved SCF failures.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.newton_max_cycle <= 0:
        parser.error("--newton-max-cycle must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    return args


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    common.rewrite_jsonl(path, rows)


def normalize_properties(
    properties_path: Path,
    density_path: Path,
    split_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Keep exactly one converged property row backed by a stored density."""
    h5_ids = common.h5_completed(density_path)
    records: dict[str, dict[str, Any]] = {}
    for row in read_jsonl_rows(properties_path):
        source_id = row.get("source_dataset_id")
        if (
            isinstance(source_id, str)
            and row.get("converged") is True
            and source_id in h5_ids
        ):
            records[source_id] = row
    ordered = [records[source_id] for source_id in split_ids if source_id in records]
    write_jsonl_rows(properties_path, ordered)
    return {row["source_dataset_id"]: row for row in ordered}


def clean_error_rows(
    errors_path: Path,
    completed: set[str],
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in read_jsonl_rows(errors_path)
        if row.get("source_dataset_id") not in completed
    ]
    write_jsonl_rows(errors_path, rows)
    return rows


def result_from_mean_field(
    record: common.MoleculeRecord,
    settings: Any,
    mf: Any,
    energy: float,
    cycles: int,
    started: float,
    initial_guess_source: str,
) -> dict[str, Any]:
    """Calculate the same density-matrix properties as generate_reference.py."""
    mol = mf.mol
    dm_raw = mf.make_rdm1()
    density_matrix = common.density_matrix_numpy(dm_raw)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    kinetic = np.asarray(mol.intor_symmetric("int1e_kin"), dtype=np.float64)
    hcore = np.asarray(common.to_numpy(mf.get_hcore()), dtype=np.float64)
    veff = mf.get_veff(mol, dm_raw)
    e_j_value = getattr(veff, "ecoul", None)
    e_xc_value = getattr(veff, "exc", None)
    if e_j_value is None or e_xc_value is None:
        raise RuntimeError("The converged Newton mean field did not expose ecoul/exc")

    e_kin = float(np.einsum("ij,ji->", density_matrix, kinetic).real)
    e_ne = float(np.einsum("ij,ji->", density_matrix, hcore - kinetic).real)
    e_j = common.scalar(e_j_value)
    e_xc = common.scalar(e_xc_value)
    e_nn = float(mol.energy_nuc())
    reconstructed = e_nn + e_kin + e_ne + e_j + e_xc
    homo, lumo, gap = common.frontier_energies(mf)
    dipole = common.dipole_from_dm(mol, density_matrix)
    electron_count = float(
        np.einsum("ij,ji->", density_matrix, overlap).real
    )
    result_record = {
        "source_dataset_id": record.source_id,
        "molecule_id": record.molecule_id,
        "dataset": settings.dataset,
        "basis": settings.basis,
        "xc": common.XC,
        "grid_level": common.GRID_LEVEL,
        "backend": settings.backend,
        "charge": 0,
        "spin": 0,
        "natm": int(mol.natm),
        "nao": int(mol.nao_nr()),
        "nelectron": int(mol.nelectron),
        "converged": True,
        "scf_solver": "newton",
        "initial_guess_source": initial_guess_source,
        "scf_cycles": int(cycles),
        "total_energy": energy,
        "total_energy_from_components": reconstructed,
        "energy_component_residual": reconstructed - energy,
        "E_kin": e_kin,
        "E_ne": e_ne,
        "E_J": e_j,
        "E_xc": e_xc,
        "E_nn": e_nn,
        "homo": homo,
        "lumo": lumo,
        "gap": gap,
        "dipole": dipole.tolist(),
        "dipole_magnitude": float(np.linalg.norm(dipole)),
        "electron_count_from_dm": electron_count,
        "electron_count_error": electron_count - float(mol.nelectron),
        "wall_time_seconds": time.perf_counter() - started,
    }
    numeric = [
        value
        for value in result_record.values()
        if isinstance(value, (float, np.floating))
    ]
    if not np.isfinite(numeric).all():
        raise FloatingPointError(f"Non-finite property for {record.source_id}")
    return {
        "record": result_record,
        "dm": density_matrix,
        "symbols": record.symbols,
        "coords": record.coords,
        "unit": record.unit,
        "cartesian": record.cartesian,
    }


def repair_one(
    record: common.MoleculeRecord,
    settings: Any,
    newton_max_cycle: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    mol = common.build_molecule(record, settings.basis)

    # The original generator discarded this terminal DM. Reproduce the same
    # conventional calculation once and retain its last density in memory.
    bootstrap_cycles = {"count": 0}
    bootstrap_mf = common.build_mean_field(mol, settings, bootstrap_cycles)
    common.scalar(bootstrap_mf.kernel())
    terminal_dm = common.density_matrix_numpy(bootstrap_mf.make_rdm1())
    initial_guess_source = "reconstructed_standard_terminal_dm"
    del bootstrap_mf
    if settings.backend == "gpu":
        common.release_gpu_memory()

    newton_cycles = {"count": 0}
    base_mf = common.build_mean_field(mol, settings, newton_cycles)
    newton_mf = base_mf.newton()
    newton_mf.conv_tol = settings.conv_tol
    newton_mf.max_cycle = newton_max_cycle
    if settings.backend == "gpu":
        import cupy as cp

        solver_dm = cp.asarray(terminal_dm)
    else:
        solver_dm = terminal_dm
    energy = common.scalar(newton_mf.kernel(dm0=solver_dm))
    if not bool(newton_mf.converged):
        raise RuntimeError(
            f"Newton SCF did not converge in {newton_max_cycle} cycles for "
            f"{record.source_id}"
        )
    cycles = max(
        int(newton_cycles["count"]),
        int(getattr(newton_mf, "cycles", 0) or 0),
    )
    return result_from_mean_field(
        record,
        settings,
        newton_mf,
        energy,
        cycles,
        started,
        initial_guess_source,
    )


def append_repair_error(path: Path, source_id: str, error: BaseException) -> None:
    common.append_jsonl(
        path,
        {
            "source_dataset_id": source_id,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
    )


def incomplete_details(
    split_ids: list[str],
    properties: dict[str, dict[str, Any]],
    density_path: Path,
    error_paths: Iterable[Path],
) -> list[dict[str, Any]]:
    """Explain why each test-set ID is still absent from the complete set."""
    density_ids = common.h5_completed(density_path)
    latest_errors: dict[str, dict[str, Any]] = {}
    for path in error_paths:
        for row in read_jsonl_rows(path):
            source_id = row.get("source_dataset_id")
            if isinstance(source_id, str):
                latest_errors[source_id] = row
    details: list[dict[str, Any]] = []
    for source_id in split_ids:
        if source_id in properties:
            continue
        error = latest_errors.get(source_id, {})
        details.append(
            {
                "source_dataset_id": source_id,
                "density_matrix_present": source_id in density_ids,
                "property_present": False,
                "last_error_type": error.get("error_type"),
                "last_error_message": error.get("message"),
            }
        )
    return details


def main() -> int:
    args = parse_args()
    output_dir = (
        args.output_root.expanduser().resolve() / args.dataset / args.basis
    )
    config_path = output_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing {config_path}; run generate_reference.py first"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "dataset": args.dataset,
        "basis": args.basis,
        "xc": common.XC,
        "grid_level": common.GRID_LEVEL,
        "density_fitting": True,
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Reference configuration mismatch: {mismatches}")

    backend = args.backend or str(config.get("backend", "gpu"))
    settings = SimpleNamespace(
        dataset=args.dataset,
        basis=args.basis,
        backend=backend,
        conv_tol=float(config.get("conv_tol", 1.0e-9)),
        max_cycle=int(config.get("max_cycle", 100)),
    )
    dataset_dir = Path(config["dataset_dir"]).expanduser().resolve()
    split_path = Path(config["data_split"]).expanduser().resolve()
    split_ids = common.load_test_ids(split_path)
    common.validate_shards(dataset_dir, split_ids)

    density_path = output_dir / "density_matrices.h5"
    properties_path = output_dir / "properties.jsonl"
    errors_path = output_dir / "errors.jsonl"
    repair_errors_path = output_dir / "repair_errors.jsonl"
    summary_path = output_dir / "summary.json"
    full_dm = config.get("dm_storage") == "full"

    properties = normalize_properties(properties_path, density_path, split_ids)
    completed = set(properties)
    clean_error_rows(errors_path, completed)
    # Include every test-set ID missing from both canonical output files. This
    # also repairs jobs that were interrupted or failed before errors.jsonl was
    # flushed, rather than only rows explicitly labelled SCF non-convergence.
    targets = [source_id for source_id in split_ids if source_id not in completed]
    if args.max_molecules is not None:
        targets = targets[: args.max_molecules]

    print(
        f"Newton repair: dataset={args.dataset}, basis={args.basis}, "
        f"backend={backend}",
        flush=True,
    )
    print(
        f"incomplete IDs found={len(targets)}, scheduled={len(targets)}, "
        f"already complete={len(completed)}",
        flush=True,
    )

    repaired: set[str] = set()
    failures = 0
    for index, record in enumerate(
        common.iter_molecules(dataset_dir, targets), start=1
    ):
        print(f"[{index}/{len(targets)}] {record.source_id}", flush=True)
        try:
            result = repair_one(record, settings, args.newton_max_cycle)
            common.append_h5(density_path, result, full_dm)
            common.append_jsonl(properties_path, result["record"])
            properties[record.source_id] = result["record"]
            repaired.add(record.source_id)
            print(
                f"  repaired: E={result['record']['total_energy']:.12f} Ha, "
                f"Newton cycles={result['record']['scf_cycles']}",
                flush=True,
            )
        except Exception as error:
            failures += 1
            append_repair_error(repair_errors_path, record.source_id, error)
            print(
                f"  ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise
        finally:
            if backend == "gpu":
                common.release_gpu_memory()

    # Canonicalize properties, remove any failed/non-converged rows, and remove
    # all historical error rows for molecules that now have complete results.
    properties = normalize_properties(properties_path, density_path, split_ids)
    completed = set(properties)
    clean_error_rows(errors_path, completed)
    clean_error_rows(repair_errors_path, completed)
    remaining = incomplete_details(
        split_ids,
        properties,
        density_path,
        (errors_path, repair_errors_path),
    )

    summary = common.summarize(properties.values(), len(split_ids))
    summary["configuration"] = config
    summary["repair"] = {
        "solver": "newton",
        "initial_guess": "reconstructed_standard_terminal_dm",
        "repaired_this_run": len(repaired),
        "failed_this_run": failures,
        "remaining_incomplete": len(remaining),
        "remaining_details": remaining[:100],
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    common.write_json(summary_path, summary)
    print(f"Results: {output_dir}", flush=True)
    print(
        f"Repaired this run: {len(repaired)}; remaining incomplete: "
        f"{len(remaining)}",
        flush=True,
    )
    for detail in remaining[:20]:
        print(
            "  incomplete: "
            f"{detail['source_dataset_id']}; "
            f"DM={detail['density_matrix_present']}; "
            f"error={detail['last_error_type']}: "
            f"{detail['last_error_message']}",
            flush=True,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
