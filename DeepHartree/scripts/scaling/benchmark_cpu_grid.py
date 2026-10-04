#!/usr/bin/env python3
"""Benchmark CPU PySCF level-3 grid construction on the scaling systems.

This script measures only the grid initialization that CPU PySCF performs on
the first DFT integration call, including its initial-density grid pruning.
Molecular construction, RKS object creation, and MINAO density construction are
outside the timer. The resulting timings can therefore be subtracted from the
corresponding CPU PySCF and CPU PySCF-DF end-to-end wall times.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from benchmark_common import (
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLES,
    file_sha256,
    load_samples,
    parse_systems,
    system_atoms,
)


GRID_LEVEL = 3
FIELDS = (
    "benchmark",
    "sample_id",
    "geometry",
    "system",
    "monomers",
    "natm",
    "nao",
    "repeat",
    "status",
    "grid_level",
    "grid_seconds",
    "n_grid_points",
    "backend",
    "with_non0tab",
    "density_pruning",
    "small_rho_cutoff",
    "error",
)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    value.add_argument("--systems", default="alkane,peg")
    value.add_argument("--repeats", type=int, default=3)
    value.add_argument("--basis", default="def2-svp")
    value.add_argument("--xc", default="PBE")
    value.add_argument("--threads", type=int, default=32)
    value.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "pyscf-cpu-grid.csv",
    )
    value.add_argument("--summary-output", type=Path)
    mode = value.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    value.add_argument("--fail-fast", action="store_true")
    return value


def completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.is_file() or not path.stat().st_size:
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"Cannot resume {path}: incompatible CSV fields")
        keys = [(row["sample_id"], int(row["repeat"])) for row in reader]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Cannot resume {path}: duplicate sample/repeat row")
    return set(keys)


def prepare_output(
    output: Path,
    config_path: Path,
    config: dict[str, Any],
    *,
    resume: bool,
    overwrite: bool,
) -> set[tuple[str, int]]:
    output.parent.mkdir(parents=True, exist_ok=True)
    exists = output.is_file() and output.stat().st_size > 0
    if exists and resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {config_path}")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("Cannot resume because benchmark configuration changed")
        return completed_keys(output)
    if exists and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output}; use --resume or --overwrite"
        )
    with output.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=FIELDS).writeheader()
        handle.flush()
        os.fsync(handle.fileno())
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return set()


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=FIELDS).writerow(record)
        handle.flush()
        os.fsync(handle.fileno())


def blank_record(sample: dict[str, Any], repeat: int) -> dict[str, Any]:
    return {
        "benchmark": "pyscf-cpu-grid",
        "sample_id": sample["sample_id"],
        "geometry": "all_trans_internal_coordinates",
        "system": sample["system"],
        "monomers": sample["monomers"],
        "natm": sample["natm"],
        "nao": "",
        "repeat": repeat,
        "status": "error",
        "grid_level": GRID_LEVEL,
        "grid_seconds": "",
        "n_grid_points": "",
        "backend": "pyscf-cpu",
        "with_non0tab": True,
        "density_pruning": True,
        "small_rho_cutoff": "",
        "error": "",
    }


def write_summary(
    output: Path,
    summary_path: Path,
    config: dict[str, Any],
    expected_runs: int,
) -> None:
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["sample_id"], int(row["natm"]))].append(row)
    aggregates = []
    for (system, sample_id, natm), members in sorted(groups.items()):
        successful = [row for row in members if row["status"] == "ok"]
        values = [float(row["grid_seconds"]) for row in successful]
        nao_values = [int(row["nao"]) for row in members if row["nao"]]
        aggregates.append(
            {
                "system": system,
                "sample_id": sample_id,
                "natm": natm,
                "nao": nao_values[0] if nao_values else None,
                "n_runs": len(members),
                "n_success": len(successful),
                "mean_grid_seconds": mean(values) if values else None,
                "std_grid_seconds": (
                    stdev(values) if len(values) > 1 else 0.0 if values else None
                ),
                "n_grid_points": (
                    int(successful[0]["n_grid_points"]) if successful else None
                ),
            }
        )
    payload = {
        "method": "pyscf-cpu-grid",
        "config": config,
        "per_run_results": str(output),
        "expected_runs": expected_runs,
        "completed_rows": len(rows),
        "complete": len(rows) == expected_runs,
        "n_success": sum(row["status"] == "ok" for row in rows),
        "n_errors": sum(row["status"] == "error" for row in rows),
        "aggregates": aggregates,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)


def main() -> None:
    args = parser().parse_args()
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if args.threads <= 0:
        raise ValueError("--threads must be positive")

    systems = parse_systems(args.systems)
    samples_path = args.samples.expanduser().resolve()
    if not samples_path.is_file():
        raise FileNotFoundError(f"Missing samples: {samples_path}")
    _manifest, samples = load_samples(samples_path, systems)

    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".csv":
        raise ValueError("--output must end in .csv")
    summary = (
        args.summary_output.expanduser().resolve()
        if args.summary_output
        else output.with_suffix(".summary.json")
    )
    config_path = output.with_suffix(".config.json")
    config = {
        "schema_version": 1,
        "method": "pyscf-cpu-grid",
        "systems": systems,
        "samples": str(samples_path),
        "samples_sha256": file_sha256(samples_path),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "repeats": args.repeats,
        "basis": args.basis,
        "xc": args.xc,
        "grid_level": GRID_LEVEL,
        "backend": "pyscf-cpu",
        "threads": args.threads,
        "with_non0tab": True,
        "density_pruning": True,
        "initial_density": "minao (constructed outside timed region)",
        "timed_region": "mf.initialize_grids(mol, dm0)",
    }
    completed = prepare_output(
        output,
        config_path,
        config,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    from pyscf import dft, gto, lib

    lib.num_threads(args.threads)
    pending = [
        (sample, repeat)
        for sample in samples
        for repeat in range(1, args.repeats + 1)
        if (sample["sample_id"], repeat) not in completed
    ]
    print(
        f"Method=pyscf-cpu-grid; level={GRID_LEVEL}; samples={len(samples)}; "
        f"repeats={args.repeats}; pending={len(pending)}",
        flush=True,
    )

    for sample, repeat in pending:
        record = blank_record(sample, repeat)
        mol = None
        mf = None
        dm0 = None
        try:
            atoms = system_atoms(sample["system"], sample["monomers"])
            mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", verbose=0)
            if mol.natm != sample["natm"]:
                raise ValueError(
                    f"Geometry atom count mismatch for {sample['sample_id']}"
                )
            record["nao"] = mol.nao_nr()
            mf = dft.RKS(mol, xc=args.xc)
            mf.init_guess = "minao"
            mf.grids.level = GRID_LEVEL
            record["small_rho_cutoff"] = f"{mf.small_rho_cutoff:.16g}"

            # CPU PySCF's first get_veff call initializes and then prunes the
            # level grid using the initial density. Construct that density
            # outside the timer so the measured value is grid setup only.
            dm0 = mf.get_init_guess(mol, key=mf.init_guess)

            started = time.perf_counter()
            mf.initialize_grids(mol, dm0)
            elapsed = time.perf_counter() - started

            record.update(
                {
                    "status": "ok",
                    "grid_seconds": f"{elapsed:.8f}",
                    "n_grid_points": len(mf.grids.coords),
                }
            )
            print(
                f"pyscf-cpu-grid {sample['sample_id']} repeat={repeat}: "
                f"{elapsed:.2f}s, points={len(mf.grids.coords)}",
                flush=True,
            )
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")
            print(
                f"ERROR pyscf-cpu-grid {sample['sample_id']} repeat={repeat}: "
                f"{record['error']}",
                flush=True,
            )
            append_record(output, record)
            if args.fail_fast:
                raise
            continue
        finally:
            del dm0, mf, mol
            gc.collect()
        append_record(output, record)

    write_summary(
        output,
        summary,
        config,
        expected_runs=len(samples) * args.repeats,
    )
    print(f"Wrote {output}", flush=True)
    print(f"Wrote {summary}", flush=True)


if __name__ == "__main__":
    main()
