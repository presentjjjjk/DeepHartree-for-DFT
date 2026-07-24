#!/usr/bin/env python3
"""Compute energy components from saved OE62 reference density matrices.

Input is the manifest written by ``select_oe62_hcnof_sample.py``.  The script
rebuilds each molecule with the metadata stored in its HDF5 group and evaluates
the saved AO density matrix once; it never starts a new SCF calculation.
Results are written to JSONL and can be resumed safely.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

from dataset_records import (
    decode,
    load_density_matrix,
    read_molecule_metadata,
    read_run_config,
)
from postprocess_electronic_structure import compute_electronic_structure
from select_oe62_hcnof_sample import ALLOWED_ELEMENTS, load_selection


def _shard_path(dataset_dir: Path, shard_name: str) -> Path:
    nested = dataset_dir / "shards" / shard_name
    return nested if nested.is_file() else dataset_dir / shard_name


def iter_selected_molecules(dataset_dir: Path, selection_path: Path, *, with_dm: bool):
    """Yield selected records in manifest order without assuming a split file."""
    import h5py

    manifest = load_selection(selection_path)
    config = read_run_config(dataset_dir)
    open_shards = {}
    try:
        for item in manifest["selected"]:
            shard_name = str(item["shard"])
            if shard_name not in open_shards:
                path = _shard_path(dataset_dir, shard_name)
                if not path.is_file():
                    raise FileNotFoundError(f"Selection shard not found: {path}")
                open_shards[shard_name] = h5py.File(path, "r")
            h5 = open_shards[shard_name]
            mol_id = str(item["mol_id"])
            group = h5["molecules"][mol_id]
            rec = read_molecule_metadata(
                group, h5.attrs, config, dataset_id=str(item["dataset_id"])
            )
            rec["shard"] = shard_name
            rec["mol_id"] = mol_id
            if not set(rec["symbols"]).issubset(ALLOWED_ELEMENTS):
                raise ValueError(f"Unsupported element in selected molecule {rec['dataset_id']}")
            shard_storage = decode(h5.attrs.get("dm_storage", "full"), "full")
            dm = load_density_matrix(group, shard_storage) if with_dm else None
            yield rec, dm
    finally:
        for h5 in open_shards.values():
            h5.close()


def completed_ids(output_path: Path) -> set[str]:
    """Return IDs already present in a valid JSONL result file."""
    if not output_path.is_file():
        return set()
    done = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and isinstance(record.get("dataset_id"), str):
                done.add(record["dataset_id"])
    return done


def compute_one(task: tuple[dict, object, str | None]) -> dict:
    rec, dm, backend_override = task
    try:
        props = compute_electronic_structure(
            rec, dm, backend_override=backend_override, compute_orbitals=False,
            compute_multipoles=False,
        )
        return {
            "status": "ok",
            "method": "saved_reference_density_matrix",
            "dataset_id": rec["dataset_id"],
            "shard": rec["shard"],
            "mol_id": rec["mol_id"],
            "energy": props["energy"],
            "E_kin": props["E_kin"],
            "E_ne": props["E_ne"],
            "E_J": props["E_J"],
            "E_xc": props["E_xc"],
            "stored_scf_energy": rec["energy"],
            "energy_minus_stored_scf": props["energy"] - rec["energy"],
            "nelec_from_dm": props["nelec_from_dm"],
            "electron_error": props["electron_error"],
            "dm_symmetry_error": props["dm_symmetry_error"],
            "natm": len(rec["symbols"]),
            "symbols": rec["symbols"],
            "basis": rec["basis"],
            "xc": rec["xc"],
            "grids_level": rec["grids_level"],
        }
    except Exception as exc:  # Keep a long batch running and record failures.
        return {
            "status": "error",
            "dataset_id": rec["dataset_id"],
            "shard": rec["shard"],
            "mol_id": rec["mol_id"],
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate OE62 reference energies and components from stored DMs"
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", default="results/oe62_hcnof_1000_reference_esprops.jsonl")
    parser.add_argument("--errors", default=None)
    parser.add_argument("--backend", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-mols", type=int, default=None)
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    selection_path = Path(args.selection).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = Path(args.errors).expanduser() if args.errors else output_path.with_suffix(".errors.jsonl")
    backend_override = None if args.backend == "auto" else args.backend
    manifest = load_selection(selection_path)
    requested = manifest["selected"]
    if args.max_mols is not None:
        requested = requested[: args.max_mols]
    done = completed_ids(output_path)
    requested_ids = {item["dataset_id"] for item in requested}
    if not done.issubset(requested_ids):
        done &= requested_ids
    print(f"Selection: {len(requested)} molecules from {selection_path}")
    print(f"Resume: {len(done)} completed; {len(requested) - len(done)} pending")
    print(f"Results: {output_path}")

    tasks = (
        (rec, dm, backend_override)
        for rec, dm in iter_selected_molecules(dataset_dir, selection_path, with_dm=True)
        if rec["dataset_id"] in requested_ids and rec["dataset_id"] not in done
    )
    workers = min(args.workers, max(1, len(requested) - len(done)))
    if args.backend == "gpu" and workers > 1:
        print("Warning: multiple GPU4PySCF worker processes can exhaust one GPU.")

    processed = errors = 0
    with output_path.open("a", encoding="utf-8") as output, error_path.open("a", encoding="utf-8") as error_output:
        if workers == 1:
            results = map(compute_one, tasks)
            pool = None
        else:
            context = multiprocessing.get_context("spawn")
            pool = context.Pool(processes=workers)
            results = pool.imap(compute_one, tasks, chunksize=1)
        try:
            for result in results:
                processed += 1
                if result["status"] == "ok":
                    output.write(json.dumps(result, allow_nan=False) + "\n")
                    output.flush()
                    print(f"[{processed}] {result['dataset_id']}")
                else:
                    errors += 1
                    error_output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    error_output.flush()
                    print(f"[ERROR] {result['dataset_id']}: {result['error_type']}")
                    if args.stop_on_error:
                        raise RuntimeError(result["error"])
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    print(f"Done: {processed - errors} successful, {errors} failed")


if __name__ == "__main__":
    main()
