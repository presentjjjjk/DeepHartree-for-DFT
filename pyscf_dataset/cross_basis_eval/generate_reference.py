#!/usr/bin/env python3
"""Generate cross-basis PBE density matrices and electronic properties."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
PROJECTS = {
    "qm9": REPOSITORY_ROOT / "DeepHartree" / "painn_qm9_l1",
    "vqm24": REPOSITORY_ROOT / "DeepHartree" / "painn_vqm24_l1",
}
DATASET_ENV = {"qm9": "QM9_DATASET_DIR", "vqm24": "VQM24_DATASET_DIR"}
DEFAULT_DATASETS = {
    "qm9": Path(__file__).resolve().parents[2] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5",
    "vqm24": Path(__file__).resolve().parents[2] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5",
}
GRID_LEVEL = 3
XC = "PBE"


@dataclass(frozen=True)
class MoleculeRecord:
    source_id: str
    molecule_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    unit: str
    cartesian: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate PBE/def2-TZVP or PBE/def2-QZVP reference density "
            "matrices and properties for a saved DeepHartree test split."
        )
    )
    parser.add_argument("--dataset", required=True, choices=sorted(PROJECTS))
    parser.add_argument(
        "--basis",
        required=True,
        type=str.lower,
        choices=("def2-tzvp", "def2-qzvp"),
    )
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--data-split", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--conv-tol", type=float, default=1.0e-9)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--max-molecules", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--full-dm",
        action="store_true",
        help="Store full matrices instead of compressed upper triangles.",
    )
    args = parser.parse_args()
    if args.conv_tol <= 0:
        parser.error("--conv-tol must be positive")
    if args.max_cycle <= 0:
        parser.error("--max-cycle must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        value = os.environ.get(DATASET_ENV[args.dataset])
        dataset_dir = Path(value) if value else DEFAULT_DATASETS[args.dataset]
    split = args.data_split or (
        PROJECTS[args.dataset] / "training_results" / "data_split.json"
    )
    paths = {
        "dataset_dir": dataset_dir.expanduser().resolve(),
        "data_split": split.expanduser().resolve(),
        "output_dir": (
            args.output_root.expanduser().resolve()
            / args.dataset
            / args.basis
        ),
    }
    for key in ("dataset_dir", "data_split"):
        if not paths[key].exists():
            hint = (
                f"; set {DATASET_ENV[args.dataset]} or pass --dataset-dir"
                if key == "dataset_dir"
                else ""
            )
            raise FileNotFoundError(f"Missing {key}: {paths[key]}{hint}")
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


def validate_shards(dataset_dir: Path, source_ids: Iterable[str]) -> None:
    for shard in sorted({value.split("::", 1)[0] for value in source_ids}):
        shard_path(dataset_dir, shard)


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


def source_value(
    group: Any,
    handle: Any,
    dataset_config: dict[str, Any],
    keys: tuple[str, ...],
    default: Any,
) -> Any:
    for key in keys:
        if key in group.attrs:
            return decode(group.attrs[key], default)
        if key in handle.attrs:
            return decode(handle.attrs[key], default)
        if key in dataset_config:
            return decode(dataset_config[key], default)
    return default


def iter_molecules(
    dataset_dir: Path, source_ids: Iterable[str]
) -> Iterator[MoleculeRecord]:
    import h5py

    config_path = dataset_dir / "run_config.json"
    dataset_config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    handles: dict[str, Any] = {}
    try:
        for source_id in source_ids:
            shard, molecule_id = source_id.split("::", 1)
            if shard not in handles:
                handles[shard] = h5py.File(shard_path(dataset_dir, shard), "r")
            handle = handles[shard]
            group = handle["molecules"][molecule_id]
            source_charge = int(
                source_value(group, handle, dataset_config, ("charge",), 0)
            )
            source_spin = int(
                source_value(group, handle, dataset_config, ("spin",), 0)
            )
            if source_charge != 0 or source_spin != 0:
                raise ValueError(
                    f"{source_id} is not neutral closed-shell in source metadata: "
                    f"charge={source_charge}, spin={source_spin}"
                )
            yield MoleculeRecord(
                source_id=source_id,
                molecule_id=molecule_id,
                symbols=tuple(str(decode(value)) for value in group["symbols"][...]),
                coords=np.asarray(group["coords"][...], dtype=np.float64),
                unit=str(
                    source_value(
                        group, handle, dataset_config, ("unit",), "Angstrom"
                    )
                ),
                cartesian=as_bool(
                    source_value(
                        group,
                        handle,
                        dataset_config,
                        ("cartesian", "cart"),
                        False,
                    )
                ),
            )
    finally:
        for handle in handles.values():
            handle.close()


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def scalar(value: Any) -> float:
    return float(to_numpy(value).reshape(-1)[0])


def build_molecule(record: MoleculeRecord, basis: str) -> Any:
    from pyscf import gto

    atom = "\n".join(
        f"{symbol} {xyz[0]:.12g} {xyz[1]:.12g} {xyz[2]:.12g}"
        for symbol, xyz in zip(record.symbols, record.coords)
    )
    return gto.M(
        atom=atom,
        basis=basis,
        charge=0,
        spin=0,
        unit=record.unit,
        cart=record.cartesian,
        verbose=0,
    )


def build_mean_field(mol: Any, args: argparse.Namespace, cycle_box: dict[str, int]) -> Any:
    if args.backend == "gpu":
        from gpu4pyscf.dft import rks

        mf = rks.RKS(mol, xc=XC)
    else:
        from pyscf import dft

        mf = dft.RKS(mol, xc=XC)
    mf = mf.density_fit()
    mf.grids.level = GRID_LEVEL
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    previous_callback = getattr(mf, "callback", None)

    def count_cycles(environment: dict[str, Any]) -> None:
        cycle = environment.get("cycle")
        if cycle is not None:
            cycle_box["count"] = max(cycle_box["count"], int(cycle) + 1)
        else:
            cycle_box["count"] += 1
        if previous_callback is not None:
            previous_callback(environment)

    mf.callback = count_cycles
    return mf


def density_matrix_numpy(dm_raw: Any) -> np.ndarray:
    array = np.asarray(to_numpy(dm_raw), dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Unsupported density-matrix shape: {array.shape}")
    return array


def frontier_energies(mf: Any) -> tuple[float, float, float]:
    energies = np.asarray(to_numpy(mf.mo_energy), dtype=np.float64)
    occupations = np.asarray(to_numpy(mf.mo_occ), dtype=np.float64)
    occupied = energies[occupations > 0]
    virtual = energies[occupations <= 0]
    if occupied.size == 0 or virtual.size == 0:
        raise ValueError("Cannot identify both occupied and virtual orbitals")
    homo = float(occupied.max())
    lumo = float(virtual.min())
    return homo, lumo, lumo - homo


def dipole_from_dm(mol: Any, density_matrix: np.ndarray) -> np.ndarray:
    charges = np.asarray(mol.atom_charges(), dtype=np.float64)
    coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    with mol.with_common_orig(np.zeros(3)):
        position = np.asarray(
            mol.intor_symmetric("int1e_r", comp=3), dtype=np.float64
        )
    return (
        np.einsum("i,ix->x", charges, coords)
        - np.einsum("xij,ji->x", position, density_matrix)
    ).real


def compute_one(record: MoleculeRecord, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    mol = build_molecule(record, args.basis)
    cycle_box = {"count": 0}
    mf = build_mean_field(mol, args, cycle_box)
    energy = scalar(mf.kernel())
    if not bool(mf.converged):
        raise RuntimeError(
            f"SCF did not converge in {args.max_cycle} cycles for {record.source_id}"
        )

    dm_raw = mf.make_rdm1()
    dm_total = density_matrix_numpy(dm_raw)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    kinetic = np.asarray(mol.intor_symmetric("int1e_kin"), dtype=np.float64)
    hcore = np.asarray(to_numpy(mf.get_hcore()), dtype=np.float64)
    veff = mf.get_veff(mol, dm_raw)
    e_j_value = getattr(veff, "ecoul", None)
    e_xc_value = getattr(veff, "exc", None)
    if e_j_value is None or e_xc_value is None:
        raise RuntimeError("The converged mean field did not expose ecoul/exc")

    e_kin = float(np.einsum("ij,ji->", dm_total, kinetic).real)
    e_ne = float(np.einsum("ij,ji->", dm_total, hcore - kinetic).real)
    e_j = scalar(e_j_value)
    e_xc = scalar(e_xc_value)
    e_nn = float(mol.energy_nuc())
    reconstructed = e_nn + e_kin + e_ne + e_j + e_xc
    homo, lumo, gap = frontier_energies(mf)
    dipole = dipole_from_dm(mol, dm_total)
    electron_count = float(np.einsum("ij,ji->", dm_total, overlap).real)

    result = {
        "source_dataset_id": record.source_id,
        "molecule_id": record.molecule_id,
        "dataset": args.dataset,
        "basis": args.basis,
        "xc": XC,
        "grid_level": GRID_LEVEL,
        "backend": args.backend,
        "charge": 0,
        "spin": 0,
        "natm": int(mol.natm),
        "nao": int(mol.nao_nr()),
        "nelectron": int(mol.nelectron),
        "converged": True,
        "scf_cycles": int(cycle_box["count"]),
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
        for value in result.values()
        if isinstance(value, (float, np.floating))
    ]
    if not np.isfinite(numeric).all():
        raise FloatingPointError(f"Non-finite property for {record.source_id}")
    return {
        "record": result,
        "dm": dm_total,
        "symbols": record.symbols,
        "coords": record.coords,
        "unit": record.unit,
        "cartesian": record.cartesian,
    }


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    records: dict[str, dict[str, Any]] = {}
    changed = False
    if not path.is_file():
        return records, changed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                source_id = value["source_dataset_id"]
                if not isinstance(source_id, str):
                    raise TypeError
            except (json.JSONDecodeError, KeyError, TypeError):
                changed = True
                continue
            if source_id in records:
                changed = True
            records[source_id] = value
    return records, changed


def rewrite_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def h5_key(source_id: str) -> str:
    molecule_id = source_id.split("::", 1)[1]
    if "/" in molecule_id:
        raise ValueError(f"Molecule ID cannot contain '/': {molecule_id!r}")
    return molecule_id


def h5_completed(path: Path) -> set[str]:
    import h5py

    if not path.is_file():
        return set()
    completed: set[str] = set()
    with h5py.File(path, "a") as handle:
        root = handle.require_group("molecules")
        for key in list(root):
            group = root[key]
            if key.startswith("__tmp__") or not ({"dm", "dm_triu"} & set(group)):
                del root[key]
                continue
            source_id = decode(group.attrs.get("source_dataset_id"))
            if source_id:
                completed.add(str(source_id))
        handle.flush()
    return completed


def matrix_dataset(group: Any, name: str, matrix: np.ndarray, full: bool) -> None:
    matrix = np.asarray(matrix, dtype=np.float64)
    options = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    if full:
        group.create_dataset(name, data=matrix, **options)
    else:
        triangle = np.triu_indices(matrix.shape[0])
        group.create_dataset(f"{name}_triu", data=matrix[triangle], **options)


def append_h5(path: Path, result: dict[str, Any], full_dm: bool) -> None:
    import h5py

    record = result["record"]
    source_id = record["source_dataset_id"]
    key = h5_key(source_id)
    temporary_key = f"__tmp__{key}"
    with h5py.File(path, "a") as handle:
        handle.attrs["format"] = "DeepHartree cross-basis reference density matrices"
        handle.attrs["dataset"] = record["dataset"]
        handle.attrs["basis"] = record["basis"]
        handle.attrs["xc"] = record["xc"]
        handle.attrs["grid_level"] = record["grid_level"]
        handle.attrs["density_fitting"] = True
        handle.attrs["dm_storage"] = "full" if full_dm else "upper_triangle"
        root = handle.require_group("molecules")
        for candidate in (temporary_key, key):
            if candidate in root:
                del root[candidate]
        group = root.create_group(temporary_key)
        matrix_dataset(group, "dm", result["dm"], full_dm)
        group.attrs["dm_shape"] = result["dm"].shape
        group.attrs["dm_storage"] = "full" if full_dm else "upper_triangle"
        string_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(
            "symbols",
            data=np.asarray(result["symbols"], dtype=string_dtype),
            dtype=string_dtype,
        )
        group.create_dataset("coords", data=np.asarray(result["coords"]))
        attributes = {
            "source_dataset_id": source_id,
            "dataset_id": record["molecule_id"],
            "molecule_id": record["molecule_id"],
            "dataset": record["dataset"],
            "basis": record["basis"],
            "xc": record["xc"],
            "auxbasis": "",
            "backend": record["backend"],
            "grid_level": record["grid_level"],
            "charge": record["charge"],
            "spin": record["spin"],
            "unit": result["unit"],
            "cart": result["cartesian"],
            "cartesian": result["cartesian"],
            "natm": record["natm"],
            "nao": record["nao"],
            "nelec": record["nelectron"],
            "nelectron": record["nelectron"],
            "energy": record["total_energy"],
            "total_energy": record["total_energy"],
            "scf_cycles": record["scf_cycles"],
            "niter": record["scf_cycles"],
            "wall_time_sec": record["wall_time_seconds"],
            "nelec_from_dm": record["electron_count_from_dm"],
            "electron_error": record["electron_count_error"],
            "converged": True,
        }
        for name, value in attributes.items():
            group.attrs[name] = value
        handle.flush()
        root.move(temporary_key, key)
        handle.flush()
        try:
            descriptor = handle.id.get_vfd_handle()
            if isinstance(descriptor, tuple):
                descriptor = descriptor[0]
            os.fsync(descriptor)
        except (AttributeError, OSError, TypeError):
            pass


def release_gpu_memory() -> None:
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except (ImportError, AttributeError):
        pass
    gc.collect()


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def summarize(records: Iterable[dict[str, Any]], expected: int) -> dict[str, Any]:
    values = list(records)
    wall_times = [float(value["wall_time_seconds"]) for value in values]
    cycles = [float(value["scf_cycles"]) for value in values]
    residuals = [abs(float(value["energy_component_residual"])) for value in values]
    return {
        "completed_molecules": len(values),
        "expected_molecules": expected,
        "complete": len(values) == expected,
        "mean_scf_cycles": float(np.mean(cycles)) if cycles else None,
        "mean_wall_time_seconds": float(np.mean(wall_times)) if wall_times else None,
        "max_abs_energy_component_residual": (
            float(np.max(residuals)) if residuals else None
        ),
    }


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    source_ids = load_test_ids(paths["data_split"])
    validate_shards(paths["dataset_dir"], source_ids)
    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / "density_matrices.h5"
    properties_path = output_dir / "properties.jsonl"
    failures_path = output_dir / "errors.jsonl"
    config_path = output_dir / "run_config.json"
    summary_path = output_dir / "summary.json"
    outputs = (h5_path, properties_path, failures_path, config_path, summary_path)
    if any(path.exists() for path in outputs) and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Outputs already exist in {output_dir}; use --resume or --overwrite"
        )
    if args.overwrite:
        for path in outputs:
            path.unlink(missing_ok=True)

    configuration = {
        "dataset": args.dataset,
        "basis": args.basis,
        "xc": XC,
        "grid_level": GRID_LEVEL,
        "density_fitting": True,
        "backend": args.backend,
        "conv_tol": args.conv_tol,
        "max_cycle": args.max_cycle,
        "dm_storage": "full" if args.full_dm else "upper_triangle",
        "dataset_dir": str(paths["dataset_dir"]),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": sha256(paths["data_split"]),
        "test_count": len(source_ids),
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    identity = (
        "dataset", "basis", "xc", "grid_level", "density_fitting", "backend",
        "conv_tol", "max_cycle", "dm_storage", "dataset_dir",
        "data_split_sha256",
    )
    if args.resume and config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        changed = [key for key in identity if previous.get(key) != configuration[key]]
        if changed:
            raise ValueError(f"Cannot resume because configuration changed: {changed}")
    else:
        write_json(config_path, configuration)

    json_records, needs_rewrite = read_jsonl(properties_path)
    h5_ids = h5_completed(h5_path)
    completed = set(json_records) & h5_ids
    if set(json_records) != completed or needs_rewrite:
        json_records = {
            source_id: value
            for source_id, value in json_records.items()
            if source_id in completed
        }
        rewrite_jsonl(properties_path, json_records.values())
    pending = [source_id for source_id in source_ids if source_id not in completed]
    if args.max_molecules is not None:
        pending = pending[: args.max_molecules]

    print(
        f"Combination: dataset={args.dataset}, basis={args.basis}, PBE, "
        f"grid=3, backend={args.backend}",
        flush=True,
    )
    print(
        f"Test set: {len(source_ids)} total, {len(completed)} completed, "
        f"{len(pending)} scheduled now",
        flush=True,
    )
    failures = 0
    for index, molecule in enumerate(
        iter_molecules(paths["dataset_dir"], pending), start=1
    ):
        print(f"[{index}/{len(pending)}] {molecule.source_id}", flush=True)
        try:
            result = compute_one(molecule, args)
            append_h5(h5_path, result, args.full_dm)
            append_jsonl(properties_path, result["record"])
            json_records[molecule.source_id] = result["record"]
            print(
                f"  E={result['record']['total_energy']:.12f} Ha, "
                f"cycles={result['record']['scf_cycles']}, "
                f"nao={result['record']['nao']}",
                flush=True,
            )
        except Exception as error:
            failures += 1
            append_jsonl(
                failures_path,
                {
                    "source_dataset_id": molecule.source_id,
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
            print(
                f"  ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise
        finally:
            if args.backend == "gpu":
                release_gpu_memory()

    final_records, _ = read_jsonl(properties_path)
    summary = summarize(final_records.values(), len(source_ids))
    summary["configuration"] = configuration
    write_json(summary_path, summary)
    print(f"Results: {output_dir}", flush=True)
    print(
        f"Completed: {summary['completed_molecules']}/{summary['expected_molecules']}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
