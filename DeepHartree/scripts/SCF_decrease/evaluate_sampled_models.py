#!/usr/bin/env python3
"""Evaluate SCF iteration reduction on reproducibly sampled small molecules.

Unlike ``evaluate.py``, which consumes a precomputed density-matrix archive,
this entry point loads the dataset-specific PaiNN checkpoint, constructs the
one-shot model density matrix in memory, and compares two fresh SCF runs on the
same molecule: GPU4PySCF's default initial guess and the model density matrix.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
REPOSITORY_ROOT = DEEPHARTREE_DIR.parent
PROPERTY_DIR = DEEPHARTREE_DIR / "scripts" / "dm_construction_and_property_calculation"
if str(PROPERTY_DIR) not in sys.path:
    sys.path.insert(0, str(PROPERTY_DIR))

from electronic_structure import (  # noqa: E402
    build_hybrid_density_matrix,
    build_one_shot_density_matrix,
)
from model_fields import (  # noqa: E402
    HYBRID_FD_STEP_BOHR,
    load_fixed_parameters,
    load_model,
    predict_ad_fields,
    predict_hybrid_fields,
    resolve_device,
)


PROJECTS = {
    "qm9": DEEPHARTREE_DIR / "painn_qm9_l1",
    "vqm24": DEEPHARTREE_DIR / "painn_vqm24_l1",
}
DATASET_ENV = {"qm9": "QM9_DATASET_DIR", "vqm24": "VQM24_DATASET_DIR"}
DEFAULT_DATASET_DIRS = {
    "qm9": Path(__file__).resolve().parents[3] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5",
    "vqm24": Path(__file__).resolve().parents[3] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5",
}
GRID_LEVEL = 3
HYBRID_COARSE_GRID_LEVEL = 0
DEFAULT_XC = "PBE"

CSV_FIELDS = (
    "dataset_id",
    "dataset",
    "method",
    "basis",
    "n_atoms",
    "n_electrons",
    "baseline_scf_iterations",
    "model_scf_iterations",
    "ric",
    "iteration_reduction",
    "iteration_reduction_percent",
    "baseline_converged",
    "model_converged",
    "baseline_energy_hartree",
    "model_energy_hartree",
    "energy_difference_hartree",
    "baseline_scf_seconds",
    "model_dm_seconds",
    "model_scf_seconds",
    "model_dm_electron_count",
    "model_dm_electron_error",
    "model_dm_symmetry_error",
    "status",
    "error",
)


@dataclass(frozen=True)
class GeometryRecord:
    dataset_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    charge: int
    spin: int
    unit: str
    cartesian: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample small test molecules, construct D0 from the corresponding "
            "PaiNN checkpoint, and compare default-guess and model-guess SCF cycles."
        )
    )
    parser.add_argument("--dataset", required=True, choices=sorted(PROJECTS))
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-split", type=Path)
    parser.add_argument("--fixed-parameter-dir", type=Path)
    parser.add_argument("--method", choices=("hybrid", "ad"), default="hybrid")
    parser.add_argument("--basis", default="def2-svp", type=str.lower)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--max-atoms", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--ao-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--output-root", type=Path, default=SCRIPT_DIR / "sampled_results"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    if args.max_atoms <= 0:
        parser.error("--max-atoms must be positive")
    if args.chunk_size <= 0 or args.ao_chunk_size <= 0:
        parser.error("chunk sizes must be positive")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def normalized_basis(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    project = PROJECTS[args.dataset]
    dataset_value = args.dataset_dir or os.environ.get(DATASET_ENV[args.dataset])
    dataset_dir = Path(dataset_value) if dataset_value else DEFAULT_DATASET_DIRS[args.dataset]
    checkpoint = args.checkpoint or project / "training_results" / "best_model.pth"
    data_split = args.data_split or project / "training_results" / "data_split.json"
    fixed_dir = args.fixed_parameter_dir or project / "core_density_fitting"
    output_dir = (
        args.output_root.expanduser().resolve()
        / args.dataset
        / args.method
        / normalized_basis(args.basis)
    )
    paths = {
        "dataset_dir": dataset_dir.expanduser().resolve(),
        "checkpoint": checkpoint.expanduser().resolve(),
        "data_split": data_split.expanduser().resolve(),
        "fixed_dir": fixed_dir.expanduser().resolve(),
        "dataset_config": dataset_dir.expanduser().resolve() / "run_config.json",
        "output_dir": output_dir,
    }
    for name in ("dataset_dir", "checkpoint", "data_split", "fixed_dir", "dataset_config"):
        if not paths[name].exists():
            hint = f" or set {DATASET_ENV[args.dataset]}" if name == "dataset_dir" else ""
            raise FileNotFoundError(f"Missing {name}: {paths[name]}{hint}")
    return paths


def load_test_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("test_ids")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{path} has no non-empty test_ids list")
    if len(values) != len(set(values)):
        raise ValueError(f"{path} contains duplicate test IDs")
    if any(not isinstance(value, str) or value.count("::") != 1 for value in values):
        raise ValueError(f"Malformed test IDs in {path}")
    return values


def shard_path(dataset_dir: Path, shard: str) -> Path:
    for candidate in (dataset_dir / "shards" / shard, dataset_dir / shard):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot find shard {shard!r} under {dataset_dir}")


def source_value(
    group: Any, handle: Any, config: Mapping[str, Any], key: str, default: Any
) -> Any:
    return decode(group.attrs.get(key, handle.attrs.get(key, config.get(key, default))), default)


def scan_small_candidates(
    dataset_dir: Path,
    test_ids: Iterable[str],
    max_atoms: int,
    config: Mapping[str, Any],
) -> list[tuple[str, int]]:
    import h5py

    candidates: list[tuple[str, int]] = []
    with ExitStack() as stack:
        handles: dict[str, Any] = {}
        for dataset_id in test_ids:
            shard, molecule_id = dataset_id.split("::", 1)
            if shard not in handles:
                handles[shard] = stack.enter_context(
                    h5py.File(shard_path(dataset_dir, shard), "r")
                )
            handle = handles[shard]
            group = handle["molecules"][molecule_id]
            n_atoms = int(group["symbols"].shape[0])
            charge = int(source_value(group, handle, config, "charge", 0))
            spin = int(source_value(group, handle, config, "spin", 0))
            if n_atoms <= max_atoms and charge == 0 and spin == 0:
                candidates.append((dataset_id, n_atoms))
    return candidates


def choose_sample(
    candidates: list[tuple[str, int]], sample_size: int, seed: int
) -> list[tuple[str, int]]:
    if len(candidates) < sample_size:
        raise ValueError(
            f"Only {len(candidates)} eligible small molecules are available; "
            f"cannot sample {sample_size}"
        )
    random_generator = random.Random(seed)
    selected = random_generator.sample(sorted(candidates), sample_size)
    return sorted(selected, key=lambda item: (item[1], item[0]))


def iter_geometries(
    dataset_dir: Path,
    dataset_ids: Iterable[str],
    config: Mapping[str, Any],
) -> Iterator[GeometryRecord]:
    import h5py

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
            yield GeometryRecord(
                dataset_id=dataset_id,
                symbols=tuple(str(decode(value)) for value in group["symbols"][...]),
                coords=np.asarray(group["coords"][...], dtype=np.float64),
                charge=int(source_value(group, handle, config, "charge", 0)),
                spin=int(source_value(group, handle, config, "spin", 0)),
                unit=str(source_value(group, handle, config, "unit", "Angstrom")),
                cartesian=as_bool(
                    group.attrs.get(
                        "cartesian",
                        group.attrs.get(
                            "cart", handle.attrs.get("cartesian", config.get("cartesian", False))
                        ),
                    )
                ),
            )


def build_molecule(record: GeometryRecord, basis: str) -> Any:
    from pyscf import gto

    atom = "\n".join(
        f"{symbol} {xyz[0]:.15g} {xyz[1]:.15g} {xyz[2]:.15g}"
        for symbol, xyz in zip(record.symbols, record.coords)
    )
    mol = gto.M(
        atom=atom,
        basis=basis,
        charge=record.charge,
        spin=record.spin,
        unit=record.unit,
        cart=record.cartesian,
        verbose=0,
    )
    if record.charge != 0 or record.spin != 0 or mol.nelectron % 2:
        raise ValueError(f"Model RKS requires a neutral closed shell: {record.dataset_id}")
    return mol


def make_grid(mol: Any, level: int) -> tuple[np.ndarray, np.ndarray]:
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    return (
        np.asarray(grids.coords, dtype=np.float64),
        np.asarray(grids.weights, dtype=np.float64),
    )


def construct_model_dm(
    mol: Any,
    model: Any,
    device: torch.device,
    method: str,
    chunk_size: int,
    ao_chunk_size: int,
    xc: str,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    if method == "ad":
        coords, weights = make_grid(mol, GRID_LEVEL)
        density, gradient, hartree, _ = predict_ad_fields(
            model, mol, coords, device, chunk_size
        )
        result = build_one_shot_density_matrix(
            mol, coords, weights, density, gradient, hartree, xc, ao_chunk_size
        )
    else:
        coarse_coords, coarse_weights = make_grid(mol, HYBRID_COARSE_GRID_LEVEL)
        fine_coords, fine_weights = make_grid(mol, GRID_LEVEL)
        fields, _, gaussian_parameters = predict_hybrid_fields(
            model, mol, coarse_coords, fine_coords, device, chunk_size
        )
        result = build_hybrid_density_matrix(
            mol,
            coarse_coords,
            coarse_weights,
            fine_coords,
            fine_weights,
            fields,
            gaussian_parameters,
            xc,
            ao_chunk_size,
        )
    return np.asarray(result["density_matrix"], dtype=np.float64), time.perf_counter() - started


def load_scf_settings(config: Mapping[str, Any], basis: str) -> dict[str, Any]:
    actual_basis = str(config.get("basis", ""))
    if normalized_basis(actual_basis) != normalized_basis(basis):
        raise ValueError(f"Dataset basis {actual_basis!r} does not match {basis!r}")
    level = config.get("grid_level", config.get("grids_level"))
    if level is None:
        raise KeyError("Dataset run_config.json has no grid_level/grids_level")
    if config.get("density_fitting") is False:
        raise ValueError("Dataset reference calculation did not use density fitting")
    auxbasis = config.get("auxbasis")
    if auxbasis is not None and not str(auxbasis).strip():
        auxbasis = None
    return {
        "xc": str(config.get("xc", DEFAULT_XC)).upper(),
        "grid_level": int(level),
        "conv_tol": float(config.get("conv_tol", 1.0e-9)),
        "max_cycle": int(config.get("max_cycle", 100)),
        "auxbasis": None if auxbasis is None else str(auxbasis),
    }


def track_scf_cycles(mean_field: Any) -> dict[str, int]:
    cycle_box = {"count": 0}
    previous = getattr(mean_field, "callback", None)

    def callback(environment: dict[str, Any]) -> None:
        cycle = environment.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            cycle_box["count"] = max(cycle_box["count"], int(cycle) + 1)
        else:
            cycle_box["count"] += 1
        if previous is not None:
            previous(environment)

    mean_field.callback = callback
    return cycle_box


def run_scf(
    mol: Any,
    settings: Mapping[str, Any],
    cupy: Any,
    density_matrix: np.ndarray | None = None,
) -> tuple[bool, int, float, float]:
    from gpu4pyscf.dft import rks

    mean_field = rks.RKS(mol, xc=settings["xc"])
    auxbasis = settings["auxbasis"]
    mean_field = (
        mean_field.density_fit()
        if auxbasis is None
        else mean_field.density_fit(auxbasis=auxbasis)
    )
    mean_field.grids.level = settings["grid_level"]
    mean_field.conv_tol = settings["conv_tol"]
    mean_field.max_cycle = settings["max_cycle"]
    cycle_box = track_scf_cycles(mean_field)
    started = time.perf_counter()
    if density_matrix is None:
        energy = mean_field.kernel()
    else:
        energy = mean_field.kernel(dm0=cupy.asarray(density_matrix))
    cupy.cuda.get_current_stream().synchronize()
    elapsed = time.perf_counter() - started
    if hasattr(energy, "get"):
        energy = energy.get()
    cycles = cycle_box["count"]
    if cycles == 0:
        for name in ("cycles", "cycle", "niter"):
            value = getattr(mean_field, name, None)
            if value is not None:
                cycles = int(value)
                break
    return bool(mean_field.converged), cycles, float(energy), elapsed


def prepare_csv(path: Path, resume: bool, overwrite: bool) -> set[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        if not resume and not overwrite:
            raise FileExistsError(f"Output exists: {path}; use --resume or --overwrite")
        if resume:
            with path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if rows and tuple(rows[0]) != CSV_FIELDS:
                raise ValueError(f"CSV schema mismatch: {path}")
            retained = [
                row
                for row in rows
                if row["status"] == "ok"
                and row["baseline_converged"] == "True"
                and row["model_converged"] == "True"
                and row["ric"]
            ]
            identifiers = [row["dataset_id"] for row in retained]
            if len(identifiers) != len(set(identifiers)):
                raise ValueError(f"Duplicate dataset IDs in {path}")
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(retained)
            return set(identifiers)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
    return set()


def append_csv(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def write_summary(path: Path, csv_path: Path, expected: int) -> dict[str, Any]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    comparable = [
        row
        for row in rows
        if row["status"] == "ok"
        and row["baseline_converged"] == "True"
        and row["model_converged"] == "True"
        and row["ric"]
    ]
    summary: dict[str, Any] = {
        "expected_molecules": expected,
        "processed_rows": len(rows),
        "comparable_molecules": len(comparable),
        "complete": len(comparable) == expected,
    }
    if comparable:
        rics = np.asarray([float(row["ric"]) for row in comparable])
        baseline = np.asarray(
            [float(row["baseline_scf_iterations"]) for row in comparable]
        )
        model = np.asarray([float(row["model_scf_iterations"]) for row in comparable])
        summary.update(
            {
                "mean_ric": float(rics.mean()),
                "median_ric": float(np.median(rics)),
                "fraction_ric_below_one": float(np.mean(rics < 1.0)),
                "mean_baseline_iterations": float(baseline.mean()),
                "mean_model_iterations": float(model.mean()),
                "mean_iteration_reduction_percent": float(
                    np.mean(100.0 * (1.0 - rics))
                ),
            }
        )
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    dataset_config = json.loads(paths["dataset_config"].read_text(encoding="utf-8"))
    settings = load_scf_settings(dataset_config, args.basis)
    test_ids = load_test_ids(paths["data_split"])
    candidates = scan_small_candidates(
        paths["dataset_dir"], test_ids, args.max_atoms, dataset_config
    )
    selected = choose_sample(candidates, args.sample_size, args.seed)
    selected_ids = [dataset_id for dataset_id, _ in selected]

    device = resolve_device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Model RIC evaluation requires a CUDA device")
    import cupy as cp

    device_index = int(device.index or 0)
    torch.cuda.set_device(device_index)
    cp.cuda.Device(device_index).use()
    fixed_parameters = load_fixed_parameters(paths["fixed_dir"])
    model = load_model(paths["checkpoint"], fixed_parameters, device)

    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scf_iterations.csv"
    config_path = output_dir / "run_config.json"
    selection_path = output_dir / "selected_molecules.json"
    summary_path = output_dir / "summary.json"
    if args.overwrite:
        for path in (csv_path, config_path, selection_path, summary_path):
            path.unlink(missing_ok=True)
    completed = prepare_csv(csv_path, args.resume, args.overwrite)

    configuration = {
        "dataset": args.dataset,
        "method": args.method,
        "basis": args.basis,
        "sample_size": args.sample_size,
        "max_atoms": args.max_atoms,
        "seed": args.seed,
        "selected_ids_sha256": hashlib.sha256(
            "\n".join(selected_ids).encode("utf-8")
        ).hexdigest(),
        "dataset_dir": str(paths["dataset_dir"]),
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_sha256": sha256(paths["checkpoint"]),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": sha256(paths["data_split"]),
        "fixed_parameter_dir": str(paths["fixed_dir"]),
        "scf_settings": settings,
        "hybrid_fd_step_bohr": HYBRID_FD_STEP_BOHR if args.method == "hybrid" else None,
        "chunk_size": args.chunk_size,
        "ao_chunk_size": args.ao_chunk_size,
        "device": str(device),
        "script_sha256": sha256(Path(__file__).resolve()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.resume and config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        identity = (
            "dataset",
            "method",
            "basis",
            "sample_size",
            "max_atoms",
            "seed",
            "selected_ids_sha256",
            "checkpoint_sha256",
            "data_split_sha256",
            "scf_settings",
            "hybrid_fd_step_bohr",
            "script_sha256",
        )
        changed = [key for key in identity if previous.get(key) != configuration.get(key)]
        if changed:
            raise ValueError(f"Cannot resume because configuration changed: {changed}")
    config_path.write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    selection_path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "source_test_count": len(test_ids),
                "eligible_count": len(candidates),
                "max_atoms": args.max_atoms,
                "seed": args.seed,
                "molecules": [
                    {"dataset_id": dataset_id, "n_atoms": n_atoms}
                    for dataset_id, n_atoms in selected
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    pending = [dataset_id for dataset_id in selected_ids if dataset_id not in completed]
    print(
        f"{args.dataset} {args.method}: eligible={len(candidates)}, "
        f"selected={len(selected_ids)}, completed={len(completed)}, pending={len(pending)}",
        flush=True,
    )
    failures = 0
    for index, record in enumerate(
        iter_geometries(paths["dataset_dir"], pending, dataset_config), start=1
    ):
        row = {field: "" for field in CSV_FIELDS}
        row.update(
            {
                "dataset_id": record.dataset_id,
                "dataset": args.dataset,
                "method": args.method,
                "basis": args.basis,
                "n_atoms": len(record.symbols),
                "status": "error",
            }
        )
        try:
            mol = build_molecule(record, args.basis)
            row["n_electrons"] = int(mol.nelectron)

            baseline_converged, baseline_cycles, baseline_energy, baseline_seconds = run_scf(
                mol, settings, cp
            )
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()

            model_dm, model_dm_seconds = construct_model_dm(
                mol,
                model,
                device,
                args.method,
                args.chunk_size,
                args.ao_chunk_size,
                settings["xc"],
            )
            symmetry_error = float(np.max(np.abs(model_dm - model_dm.T)))
            overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
            electron_count = float(np.einsum("ij,ji->", model_dm, overlap).real)
            electron_error = electron_count - float(mol.nelectron)
            if not np.isfinite(model_dm).all() or symmetry_error > 1.0e-8:
                raise ValueError(
                    f"Invalid model density matrix: symmetry error={symmetry_error:.3e}"
                )

            model_converged, model_cycles, model_energy, model_seconds = run_scf(
                mol, settings, cp, model_dm
            )
            row.update(
                {
                    "baseline_scf_iterations": baseline_cycles,
                    "model_scf_iterations": model_cycles,
                    "baseline_converged": str(baseline_converged),
                    "model_converged": str(model_converged),
                    "baseline_energy_hartree": f"{baseline_energy:.16g}",
                    "model_energy_hartree": f"{model_energy:.16g}",
                    "energy_difference_hartree": f"{model_energy - baseline_energy:.16g}",
                    "baseline_scf_seconds": f"{baseline_seconds:.6f}",
                    "model_dm_seconds": f"{model_dm_seconds:.6f}",
                    "model_scf_seconds": f"{model_seconds:.6f}",
                    "model_dm_electron_count": f"{electron_count:.16g}",
                    "model_dm_electron_error": f"{electron_error:.16g}",
                    "model_dm_symmetry_error": f"{symmetry_error:.16g}",
                    "status": "ok",
                }
            )
            if baseline_converged and model_converged and baseline_cycles > 0:
                ric = model_cycles / baseline_cycles
                row.update(
                    {
                        "ric": f"{ric:.16g}",
                        "iteration_reduction": baseline_cycles - model_cycles,
                        "iteration_reduction_percent": f"{100.0 * (1.0 - ric):.16g}",
                    }
                )
            print(
                f"[{index}/{len(pending)}] {record.dataset_id}: "
                f"baseline={baseline_cycles}, model={model_cycles}, "
                f"RIC={row['ric'] or 'N/A'}",
                flush=True,
            )
        except Exception as error:
            failures += 1
            row["error"] = (
                f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            ).replace("\n", " | ")
            print(
                f"[{index}/{len(pending)}] {record.dataset_id}: "
                f"ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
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

    summary = write_summary(summary_path, csv_path, len(selected_ids))
    summary["configuration"] = configuration
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results: {output_dir}", flush=True)
    if "mean_ric" in summary:
        print(
            f"Mean RIC={summary['mean_ric']:.6f}; "
            f"fraction RIC<1={summary['fraction_ric_below_one']:.3%}",
            flush=True,
        )
    return 1 if failures or not summary["complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
