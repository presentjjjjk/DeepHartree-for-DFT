#!/usr/bin/env python3
"""Construct one-shot density matrices and evaluate properties on a test set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch

from electronic_structure import (
    AU_DIPOLE_TO_DEBYE,
    HARTREE_TO_EV,
    build_hybrid_density_matrix,
    build_one_shot_density_matrix,
    density_matrix_properties,
    dipole_from_density_matrix,
    dipole_from_partial_charges,
    ensure_finite_mapping,
    fixed_point_density_error,
    occupied_subspace_overlap,
    scalar_errors,
)
from model_fields import (
    HYBRID_FD_STEP_BOHR,
    load_fixed_parameters,
    load_model,
    predict_ad_fields,
    predict_hybrid_fields,
    resolve_device,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
REPOSITORY_ROOT = DEEPHARTREE_DIR.parent
CROSS_BASIS_RESULTS = (
    REPOSITORY_ROOT / "pyscf_dataset" / "cross_basis_eval" / "results"
)
REF_PROPERTIES_DIR = SCRIPT_DIR.parent / "ref_properties"
GRID_LEVEL = 3
HYBRID_COARSE_GRID_LEVEL = 0
HYBRID_GLOBAL_XC_GRID_LEVEL = 3
DEFAULT_XC = "PBE"
SUPPORTED_BASES = ("def2-svp", "def2-tzvp", "def2-qzvp")
RESULT_SCHEMA_VERSION = 4
PROJECTS = {
    "qm9": DEEPHARTREE_DIR / "painn_qm9_l1",
    "vqm24": DEEPHARTREE_DIR / "painn_vqm24_l1",
}
DATASET_ENV = {
    "qm9": "QM9_DATASET_DIR",
    "vqm24": "VQM24_DATASET_DIR",
}
DEFAULT_DATASET_DIRS = {
    "qm9": Path(__file__).resolve().parents[3] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5",
    "vqm24": Path(__file__).resolve().parents[3] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5",
}
ENERGY_PROPERTIES = (
    "total_energy", "harris_energy", "E_kin", "E_ne", "E_J", "E_xc",
    "homo", "lumo", "gap",
)


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    shard: str
    molecule_id: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    charge: int
    spin: int
    unit: str
    cartesian: bool
    reference_basis: str
    reference_dm: np.ndarray
    reference_properties: dict[str, Any]
    reference_source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate AD or multilevel-hybrid PaiNN fields, construct D^(0), "
            "save each DM, and report one-shot property errors."
        )
    )
    parser.add_argument("--dataset", required=True, choices=sorted(PROJECTS))
    parser.add_argument("--method", required=True, choices=("ad", "hybrid"))
    parser.add_argument(
        "--basis",
        default="def2-svp",
        type=str.lower,
        choices=SUPPORTED_BASES,
    )
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-split", type=Path)
    parser.add_argument("--fixed-parameter-dir", type=Path)
    parser.add_argument(
        "--ref-properties-dir",
        type=Path,
        default=REF_PROPERTIES_DIR,
        help=(
            "Directory containing qm9_test_ref_esprops.jsonl and "
            "vqm24_test_ref_esprops.jsonl; used for def2-SVP properties."
        ),
    )
    parser.add_argument(
        "--cross-basis-root",
        type=Path,
        default=CROSS_BASIS_RESULTS,
        help=(
            "Root containing cross_basis_eval results/<dataset>/<basis>; "
            "used for def2-TZVP and def2-QZVP truth."
        ),
    )
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument(
        "--xc", default=DEFAULT_XC, type=str.upper, choices=(DEFAULT_XC,)
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5000,
        help=(
            "Model grid points per inference chunk (default: 5000); CUDA OOM "
            "retries automatically reduce it."
        ),
    )
    parser.add_argument(
        "--ao-chunk-size",
        type=int,
        default=4096,
        help="grid points per AO integration block (default: 4096)",
    )
    parser.add_argument("--max-molecules", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.chunk_size < 0:
        parser.error("--chunk-size must be non-negative")
    if args.ao_chunk_size <= 0:
        parser.error("--ao-chunk-size must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    return args


def normalized_basis(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def basis_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot create output name from basis {value!r}")
    return slug


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    project = PROJECTS[args.dataset]
    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        value = os.environ.get(DATASET_ENV[args.dataset])
        dataset_dir = Path(value) if value else DEFAULT_DATASET_DIRS[args.dataset]
    checkpoint = args.checkpoint or project / "training_results" / "best_model.pth"
    data_split = args.data_split or project / "training_results" / "data_split.json"
    fixed_dir = args.fixed_parameter_dir or project / "core_density_fitting"
    method_dir = args.method
    output_dir = (
        args.output_root.expanduser().resolve()
        / args.dataset
        / method_dir
        / basis_slug(args.basis)
    )
    paths = {
        "project": project.resolve(),
        "dataset_dir": dataset_dir.expanduser().resolve(),
        "checkpoint": checkpoint.expanduser().resolve(),
        "data_split": data_split.expanduser().resolve(),
        "fixed_dir": fixed_dir.expanduser().resolve(),
        "output_dir": output_dir,
    }
    for key in ("dataset_dir", "checkpoint", "data_split", "fixed_dir"):
        if not paths[key].exists():
            hint = (
                f" or set {DATASET_ENV[args.dataset]}"
                if key == "dataset_dir" else ""
            )
            raise FileNotFoundError(f"Missing {key}: {paths[key]}{hint}")
    if args.basis == "def2-svp":
        reference_dir = args.ref_properties_dir.expanduser().resolve()
        reference_properties = (
            reference_dir / f"{args.dataset}_test_ref_esprops.jsonl"
        )
        if not reference_properties.is_file():
            raise FileNotFoundError(
                f"Missing def2-SVP reference properties: {reference_properties}"
            )
        paths.update(
            {
                "reference_dir": reference_dir,
                "reference_properties": reference_properties,
            }
        )
    else:
        reference_dir = (
            args.cross_basis_root.expanduser().resolve()
            / args.dataset
            / args.basis
        )
        reference_files = {
            "reference_dir": reference_dir,
            "reference_h5": reference_dir / "density_matrices.h5",
            "reference_properties": reference_dir / "properties.jsonl",
            "reference_config": reference_dir / "run_config.json",
            "reference_summary": reference_dir / "summary.json",
        }
        for key, path in reference_files.items():
            if key != "reference_dir" and not path.is_file():
                raise FileNotFoundError(
                    f"Missing cross-basis reference artifact {key}: {path}. "
                    "Complete pyscf_dataset/cross_basis_eval first."
                )
        paths.update(reference_files)
    return paths


def load_test_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    test_ids = payload.get("test_ids")
    if not isinstance(test_ids, list) or not test_ids:
        raise ValueError(f"{path} has no non-empty test_ids list")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{path} contains duplicate test IDs")
    if any(
        not isinstance(value, str)
        or value.count("::") != 1
        or not all(value.split("::", 1))
        for value in test_ids
    ):
        raise ValueError(f"Malformed test IDs in {path}")
    return test_ids


def shard_path(dataset_dir: Path, shard: str) -> Path:
    for candidate in (dataset_dir / "shards" / shard, dataset_dir / shard):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Dataset shard {shard!r} not found under {dataset_dir}")


def validate_split(dataset_dir: Path, test_ids: Iterable[str]) -> None:
    for shard in sorted({value.split("::", 1)[0] for value in test_ids}):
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


def boolean(value: object, default: bool = False) -> bool:
    value = decode(value, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def restore_dm(group: Any, shard_attrs: Any, dataset_config: dict[str, Any]) -> np.ndarray:
    storage = decode(
        group.attrs.get(
            "dm_storage",
            shard_attrs.get("dm_storage", dataset_config.get("dm_storage", "full")),
        ),
        "full",
    )
    if "dm_triu" in group or storage == "upper_triangle":
        if "dm_shape" not in group.attrs:
            raise KeyError("Upper-triangle DM has no dm_shape attribute")
        shape = tuple(int(value) for value in np.asarray(group.attrs["dm_shape"]))
        triangle = np.triu_indices(shape[0])
        name = "dm_triu" if "dm_triu" in group else "dm"
        dm = np.zeros(shape, dtype=np.float64)
        dm[triangle] = np.asarray(group[name][...], dtype=np.float64).ravel()
        return dm + dm.T - np.diag(np.diag(dm))
    dm = np.asarray(group["dm"][...], dtype=np.float64)
    if dm.ndim == 3 and dm.shape[0] == 2:
        dm = dm.sum(axis=0)
    return dm


def source_attr(
    group: Any,
    handle: Any,
    dataset_config: dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    return decode(
        group.attrs.get(key, handle.attrs.get(key, dataset_config.get(key, default))),
        default,
    )


def load_svp_properties(
    path: Path,
    dataset: str,
    test_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    requested_ids = list(test_ids)
    properties: dict[str, dict[str, Any]] = {}
    required_numeric = (
        "energy", "E_kin", "E_ne", "E_J", "E_xc", "homo", "lumo",
        "homo_lumo_gap", "nelec_from_dm", "electron_error",
        "dm_symmetry_error",
    )
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                dataset_id = value["dataset_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(
                    f"Invalid def2-SVP reference property at line {line_number}"
                ) from error
            if dataset_id in properties:
                raise ValueError(
                    f"Duplicate def2-SVP reference property for {dataset_id}"
                )
            if not isinstance(dataset_id, str) or dataset_id.count("::") != 1:
                raise ValueError(
                    f"Malformed dataset_id at {path}:{line_number}"
                )
            shard, molecule_id = dataset_id.split("::", 1)
            expected_row = {
                "shard": shard,
                "mol_id": molecule_id,
                "charge": 0,
                "spin": 0,
                "basis": "def2-svp",
                "xc": DEFAULT_XC,
                "grids_level": GRID_LEVEL,
            }
            row_mismatches = {}
            for key, expected in expected_row.items():
                actual = value.get(key)
                if key == "basis":
                    matches = (
                        normalized_basis(str(actual))
                        == normalized_basis(expected)
                    )
                elif key == "xc":
                    matches = str(actual).upper() == expected
                else:
                    matches = actual == expected
                if not matches:
                    row_mismatches[key] = (actual, expected)
            if row_mismatches:
                raise ValueError(
                    f"def2-SVP reference mismatch for {dataset_id}: "
                    f"{row_mismatches}"
                )
            try:
                numeric = {
                    name: float(value[name]) for name in required_numeric
                }
                dipole = np.asarray(value["dipole"], dtype=np.float64)
                natm = int(value["natm"])
                nao = int(value["nao"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric property for {dataset_id}"
                ) from error
            if (
                not all(np.isfinite(number) for number in numeric.values())
                or dipole.shape != (3,)
                or not np.all(np.isfinite(dipole))
                or natm <= 0
                or nao <= 0
            ):
                raise ValueError(f"Non-finite or invalid property for {dataset_id}")

            normalized = dict(value)
            normalized["total_energy"] = numeric["energy"]
            normalized["gap"] = numeric["homo_lumo_gap"]
            normalized["dipole"] = dipole.tolist()
            normalized["dipole_magnitude"] = float(np.linalg.norm(dipole))
            normalized["E_nn"] = float(
                numeric["energy"]
                - numeric["E_kin"]
                - numeric["E_ne"]
                - numeric["E_J"]
                - numeric["E_xc"]
            )
            normalized["grid_level"] = GRID_LEVEL
            properties[dataset_id] = normalized

    requested = set(requested_ids)
    available = set(properties)
    missing = sorted(requested - available)
    extra = sorted(available - requested)
    if missing or extra:
        details = []
        if missing:
            details.append(
                f"missing {len(missing)} IDs (first: {missing[0]})"
            )
        if extra:
            details.append(f"contains {len(extra)} extra IDs (first: {extra[0]})")
        raise ValueError(
            f"{path} does not exactly match the {dataset} test split: "
            + "; ".join(details)
        )
    return {dataset_id: properties[dataset_id] for dataset_id in requested_ids}


def load_cross_basis_properties(
    paths: dict[str, Path],
    args: argparse.Namespace,
    test_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    config = json.loads(paths["reference_config"].read_text(encoding="utf-8"))
    summary = json.loads(paths["reference_summary"].read_text(encoding="utf-8"))
    expected_config = {
        "dataset": args.dataset,
        "basis": args.basis,
        "xc": DEFAULT_XC,
        "grid_level": GRID_LEVEL,
        "density_fitting": True,
    }
    mismatches = {
        key: (config.get(key), expected)
        for key, expected in expected_config.items()
        if config.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"Cross-basis reference configuration mismatch: {mismatches}"
        )
    if not bool(summary.get("complete")):
        raise ValueError(
            f"Cross-basis reference is incomplete: {paths['reference_summary']}"
        )
    if int(summary.get("completed_molecules", -1)) != len(test_ids):
        raise ValueError(
            "Cross-basis completed count does not match the selected test split: "
            f"{summary.get('completed_molecules')} != {len(test_ids)}"
        )

    properties: dict[str, dict[str, Any]] = {}
    with paths["reference_properties"].open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                source_id = value["source_dataset_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(
                    f"Invalid cross-basis property at line {line_number}"
                ) from error
            if source_id in properties:
                raise ValueError(
                    f"Duplicate cross-basis property for {source_id}"
                )
            expected_row = {
                "dataset": args.dataset,
                "basis": args.basis,
                "xc": DEFAULT_XC,
                "grid_level": GRID_LEVEL,
                "converged": True,
            }
            row_mismatches = {
                key: (value.get(key), expected)
                for key, expected in expected_row.items()
                if value.get(key) != expected
            }
            if row_mismatches:
                raise ValueError(
                    f"Cross-basis property mismatch for {source_id}: "
                    f"{row_mismatches}"
                )
            properties[source_id] = value

    requested = set(test_ids)
    missing = sorted(requested - set(properties))
    if missing:
        raise KeyError(
            f"Cross-basis properties are missing {len(missing)} test molecules; "
            f"first missing ID: {missing[0]}"
        )

    import h5py

    with h5py.File(paths["reference_h5"], "r") as handle:
        if "molecules" not in handle:
            raise KeyError(f"No /molecules group in {paths['reference_h5']}")
        groups = handle["molecules"]
        for source_id in test_ids:
            molecule_id = source_id.split("::", 1)[1]
            if molecule_id not in groups:
                raise KeyError(
                    f"Cross-basis HDF5 is missing molecule {molecule_id!r}"
                )
            group = groups[molecule_id]
            if not ({"dm", "dm_triu"} & set(group)):
                raise KeyError(f"Cross-basis molecule {molecule_id!r} has no DM")
            stored_source_id = str(
                decode(group.attrs.get("source_dataset_id"), "")
            )
            if stored_source_id != source_id:
                raise ValueError(
                    f"Cross-basis source ID mismatch for {molecule_id}: "
                    f"{stored_source_id!r} != {source_id!r}"
                )
    return {source_id: properties[source_id] for source_id in test_ids}


def load_reference_properties(
    paths: dict[str, Path],
    args: argparse.Namespace,
    test_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    if args.basis == "def2-svp":
        return load_svp_properties(
            paths["reference_properties"], args.dataset, test_ids
        )
    return load_cross_basis_properties(paths, args, test_ids)


def iter_records(
    dataset_dir: Path,
    dataset_ids: Iterable[str],
    basis: str,
    reference_h5_path: Path | None,
    reference_properties_by_id: dict[str, dict[str, Any]],
) -> Iterator[DatasetRecord]:
    import h5py

    config_path = dataset_dir / "run_config.json"
    dataset_config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    handles: dict[str, Any] = {}
    reference_handle = (
        h5py.File(reference_h5_path, "r")
        if reference_h5_path is not None
        else None
    )
    try:
        for dataset_id in dataset_ids:
            shard, molecule_id = dataset_id.split("::", 1)
            if shard not in handles:
                handles[shard] = h5py.File(shard_path(dataset_dir, shard), "r")
            handle = handles[shard]
            group = handle["molecules"][molecule_id]
            coords = np.asarray(group["coords"][...], dtype=np.float64)
            symbols = tuple(str(decode(value)) for value in group["symbols"][...])
            if reference_handle is None:
                reference_group = group
                reference_attrs = handle.attrs
                reference_config = dataset_config
                reference_source = "ref_properties"
            else:
                reference_group = reference_handle["molecules"][molecule_id]
                reference_attrs = reference_handle.attrs
                reference_config = {}
                reference_source = "cross_basis_eval"
                reference_coords = np.asarray(
                    reference_group["coords"][...], dtype=np.float64
                )
                reference_symbols = tuple(
                    str(decode(value))
                    for value in reference_group["symbols"][...]
                )
                if reference_symbols != symbols or not np.allclose(
                    reference_coords, coords, rtol=0.0, atol=1.0e-10
                ):
                    raise ValueError(
                        f"Cross-basis geometry mismatch for {dataset_id}"
                    )
            actual_reference_basis = (
                str(
                    source_attr(
                        reference_group,
                        handle,
                        dataset_config,
                        "basis",
                        "def2-svp",
                    )
                )
                if reference_handle is None
                else str(
                    decode(
                        reference_group.attrs.get(
                            "basis", reference_attrs.get("basis", basis)
                        )
                    )
                )
            )
            if normalized_basis(actual_reference_basis) != normalized_basis(basis):
                raise ValueError(
                    f"Reference basis mismatch for {dataset_id}: "
                    f"{actual_reference_basis!r} != {basis!r}"
                )
            yield DatasetRecord(
                dataset_id=dataset_id,
                shard=shard,
                molecule_id=molecule_id,
                symbols=symbols,
                coords=coords,
                charge=int(source_attr(group, handle, dataset_config, "charge", 0)),
                spin=int(source_attr(group, handle, dataset_config, "spin", 0)),
                unit=str(
                    source_attr(group, handle, dataset_config, "unit", "Angstrom")
                ),
                cartesian=boolean(
                    group.attrs.get(
                        "cartesian",
                        handle.attrs.get(
                            "cartesian", dataset_config.get("cartesian", False)
                        ),
                    )
                ),
                reference_basis=actual_reference_basis,
                reference_dm=restore_dm(
                    reference_group, reference_attrs, reference_config
                ),
                reference_properties=reference_properties_by_id[dataset_id],
                reference_source=reference_source,
            )
    finally:
        for handle in handles.values():
            handle.close()
        if reference_handle is not None:
            reference_handle.close()


def build_molecule(record: DatasetRecord, basis: str) -> Any:
    from pyscf import gto

    atom = "\n".join(
        f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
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
    if record.charge != 0 or mol.spin != 0 or mol.nelectron % 2:
        raise ValueError(
            "The trained model and one-shot RKS construction require a neutral "
            f"closed-shell molecule, but {record.dataset_id} has "
            f"charge={record.charge}, nelectron={mol.nelectron}, spin={mol.spin}"
        )
    return mol


def make_grid(mol: Any, level: int) -> tuple[np.ndarray, np.ndarray]:
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(level)
    grids.build()
    return (
        np.asarray(grids.coords, dtype=np.float64),
        np.asarray(grids.weights, dtype=np.float64),
    )


def json_completed(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    records: dict[str, dict[str, Any]] = {}
    changed = False
    if not path.is_file():
        return records, changed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                dataset_id = record["dataset_id"]
                if not isinstance(dataset_id, str):
                    raise TypeError
            except (json.JSONDecodeError, KeyError, TypeError):
                changed = True
                continue
            if dataset_id in records:
                changed = True
            records[dataset_id] = record
    return records, changed


def rewrite_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def h5_key(dataset_id: str) -> str:
    return hashlib.sha1(dataset_id.encode("utf-8")).hexdigest()


def h5_completed(path: Path) -> set[str]:
    import h5py

    if not path.is_file():
        return set()
    completed = set()
    with h5py.File(path, "a") as handle:
        molecules = handle.require_group("molecules")
        for key in list(molecules):
            group = molecules[key]
            if key.startswith("__tmp__") or "dm" not in group:
                del molecules[key]
                continue
            dataset_id = decode(group.attrs.get("dataset_id"), None)
            if dataset_id:
                completed.add(str(dataset_id))
        handle.flush()
    return completed


def append_density_matrix(
    path: Path,
    dataset_id: str,
    density_matrix: np.ndarray,
    basis: str,
    method: str,
) -> None:
    import h5py

    key = h5_key(dataset_id)
    temporary_key = f"__tmp__{key}"
    with h5py.File(path, "a") as handle:
        molecules = handle.require_group("molecules")
        if temporary_key in molecules:
            del molecules[temporary_key]
        if key in molecules:
            del molecules[key]
        group = molecules.create_group(temporary_key)
        group.create_dataset(
            "dm",
            data=np.asarray(density_matrix, dtype=np.float64),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        group.attrs["dataset_id"] = dataset_id
        group.attrs["basis"] = basis
        group.attrs["method"] = method
        if method == "hybrid":
            group.attrs["hybrid_fd_step_bohr"] = HYBRID_FD_STEP_BOHR
            group.attrs["coarse_grid_level"] = HYBRID_COARSE_GRID_LEVEL
            group.attrs["global_xc_grid_level"] = HYBRID_GLOBAL_XC_GRID_LEVEL
        handle.flush()
        molecules.move(temporary_key, key)
        handle.flush()
        try:
            descriptor = handle.id.get_vfd_handle()
            if isinstance(descriptor, tuple):
                descriptor = descriptor[0]
            os.fsync(descriptor)
        except (AttributeError, OSError, TypeError):
            pass


def append_error(path: Path, dataset_id: str, error: BaseException) -> None:
    payload = {
        "dataset_id": dataset_id,
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "error_type": type(error).__name__,
        "message": str(error),
        "traceback": traceback.format_exc(),
    }
    append_jsonl(path, payload)


def reference_properties(
    record: DatasetRecord,
    mol: Any,
    xc: str,
) -> dict[str, Any]:
    properties = dict(record.reference_properties)
    required = (
        "total_energy", "E_kin", "E_ne", "E_J", "E_xc", "E_nn",
        "homo", "lumo", "gap", "dipole", "dipole_magnitude",
    )
    missing = [name for name in required if name not in properties]
    if missing:
        raise KeyError(
            f"Reference properties missing {missing} for {record.dataset_id}"
        )
    if normalized_basis(str(properties.get("basis", ""))) != normalized_basis(
        record.reference_basis
    ):
        raise ValueError(
            f"Reference property basis mismatch for {record.dataset_id}"
        )
    if str(properties.get("xc", "")).upper() != xc.upper():
        raise ValueError(
            f"Reference property XC mismatch for {record.dataset_id}"
        )
    if int(properties.get("natm", mol.natm)) != mol.natm:
        raise ValueError(f"Reference natm mismatch for {record.dataset_id}")
    if int(properties.get("nao", mol.nao_nr())) != mol.nao_nr():
        raise ValueError(f"Reference nao mismatch for {record.dataset_id}")

    # Cross-basis artifacts were generated together, so this is a useful
    # consistency check.  For def2-SVP, reference properties are deliberately
    # consumed directly from scripts/ref_properties and are never recomputed
    # from the reference density matrix.
    if record.reference_source == "cross_basis_eval":
        stored_dipole = np.asarray(properties["dipole"], dtype=np.float64)
        reconstructed_dipole = dipole_from_density_matrix(mol, record.reference_dm)
        dipole_consistency = float(
            np.max(np.abs(stored_dipole - reconstructed_dipole))
        )
        if dipole_consistency > 1.0e-7:
            raise ValueError(
                f"Cross-basis dipole/DM mismatch {dipole_consistency:.3e} for "
                f"{record.dataset_id}"
            )
        properties["dipole_dm_max_abs_difference"] = dipole_consistency
    properties["reference_source"] = record.reference_source
    return properties


def evaluate_record(
    record: DatasetRecord,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    mol = build_molecule(record, args.basis)
    grid_started = time.perf_counter()
    if args.method == "ad":
        fine_grid_coords, fine_grid_weights = make_grid(mol, GRID_LEVEL)
        coarse_grid_coords = coarse_grid_weights = None
    else:
        coarse_grid_coords, coarse_grid_weights = make_grid(
            mol, HYBRID_COARSE_GRID_LEVEL
        )
        fine_grid_coords, fine_grid_weights = make_grid(
            mol, HYBRID_GLOBAL_XC_GRID_LEVEL
        )
    grid_seconds = time.perf_counter() - grid_started

    fields_started = time.perf_counter()
    if args.method == "ad":
        density, gradient, v_h, atom_electron_charges = predict_ad_fields(
            model, mol, fine_grid_coords, device, chunk_size
        )
        hybrid_fields = gaussian_parameters = None
    else:
        hybrid_fields, atom_electron_charges, gaussian_parameters = (
            predict_hybrid_fields(
                model,
                mol,
                coarse_grid_coords,
                fine_grid_coords,
                device,
                chunk_size,
            )
        )
        density = gradient = v_h = None
    fields_seconds = time.perf_counter() - fields_started

    one_shot_started = time.perf_counter()
    if args.method == "ad":
        one_shot = build_one_shot_density_matrix(
            mol,
            fine_grid_coords,
            fine_grid_weights,
            density,
            gradient,
            v_h,
            args.xc,
            args.ao_chunk_size,
        )
        fp_grid_coords = fine_grid_coords
        fp_grid_weights = fine_grid_weights
        fp_density = density
    else:
        one_shot = build_hybrid_density_matrix(
            mol,
            coarse_grid_coords,
            coarse_grid_weights,
            fine_grid_coords,
            fine_grid_weights,
            hybrid_fields,
            gaussian_parameters,
            args.xc,
            args.ao_chunk_size,
        )
        fp_grid_coords = coarse_grid_coords
        fp_grid_weights = coarse_grid_weights
        fp_density = hybrid_fields["coarse_total_density"]
    dm_model = one_shot["density_matrix"]
    model_props = density_matrix_properties(
        mol,
        dm_model,
        args.xc,
        GRID_LEVEL,
        orbital_energies=one_shot["orbital_energies"],
    )
    model_props["harris_energy"] = float(one_shot["harris_energy"])
    partial_charges, model_dipole = dipole_from_partial_charges(
        mol, atom_electron_charges
    )
    model_props["dipole"] = model_dipole.tolist()
    model_props["dipole_magnitude"] = float(np.linalg.norm(model_dipole))
    model_props["partial_charges"] = partial_charges.tolist()
    model_props["partial_charge_sum"] = float(partial_charges.sum())
    delta_fp = fixed_point_density_error(
        mol,
        fp_grid_coords,
        fp_grid_weights,
        fp_density,
        dm_model,
        args.ao_chunk_size,
    )
    one_shot_seconds = time.perf_counter() - one_shot_started

    errors: dict[str, Any] = {
        "delta_FP": {"absolute_error": float(delta_fp), "reference": 0.0}
    }
    if record.reference_dm.shape != dm_model.shape:
        raise ValueError(
            f"Reference DM shape {record.reference_dm.shape} does not match "
            f"selected-basis DM shape {dm_model.shape}"
        )
    reference = reference_properties(record, mol, args.xc)
    for name in (
        "total_energy", "E_kin", "E_ne", "E_J", "E_xc",
        "homo", "lumo", "gap",
    ):
        errors[name] = scalar_errors(model_props[name], reference[name])
    errors["harris_energy"] = scalar_errors(
        model_props["harris_energy"], reference["total_energy"]
    )
    errors["dipole_magnitude"] = scalar_errors(
        model_props["dipole_magnitude"], reference["dipole_magnitude"]
    )
    o_occ = occupied_subspace_overlap(mol, dm_model, record.reference_dm)
    errors["O_occ"] = {
        "signed_error": float(o_occ - 1.0),
        "absolute_error": abs(float(o_occ - 1.0)),
        "reference": 1.0,
    }

    component_errors = [
        errors[name]["signed_error"]
        for name in ("E_kin", "E_ne", "E_J", "E_xc")
    ]
    errors["energy_component_cancellation"] = {
        "sum_absolute_component_errors": float(np.abs(component_errors).sum()),
        "absolute_total_energy_error": errors["total_energy"]["absolute_error"],
    }

    result = {
        "dataset_id": record.dataset_id,
        "dataset": args.dataset,
        "method": args.method,
        "hybrid_fd_step_bohr": (
            HYBRID_FD_STEP_BOHR if args.method == "hybrid" else None
        ),
        "basis": args.basis,
        "reference_basis": record.reference_basis,
        "grid_level": GRID_LEVEL if args.method == "ad" else None,
        "coarse_grid_level": (
            HYBRID_COARSE_GRID_LEVEL if args.method == "hybrid" else None
        ),
        "global_xc_grid_level": (
            HYBRID_GLOBAL_XC_GRID_LEVEL if args.method == "hybrid" else None
        ),
        "property_grid_level": GRID_LEVEL,
        "fixed_point_grid_level": (
            GRID_LEVEL if args.method == "ad" else HYBRID_COARSE_GRID_LEVEL
        ),
        "xc": args.xc,
        "natm": int(mol.natm),
        "nao": int(mol.nao_nr()),
        "nelectron": int(mol.nelectron),
        "n_grid_points": int(
            len(fine_grid_coords)
            + (len(coarse_grid_coords) if coarse_grid_coords is not None else 0)
        ),
        "coarse_grid_points": (
            int(len(coarse_grid_coords)) if coarse_grid_coords is not None else 0
        ),
        "fine_global_xc_grid_points": (
            int(len(fine_grid_coords)) if args.method == "hybrid" else 0
        ),
        "prediction": model_props,
        "reference": reference,
        "reference_available": True,
        "O_occ": o_occ,
        "delta_FP": float(delta_fp),
        "errors": errors,
        "timings_seconds": {
            "grid": grid_seconds,
            "model_fields": fields_seconds,
            "analytic_global_j": float(
                one_shot.get("analytic_global_j_seconds", 0.0)
            ),
            "one_shot_and_properties": one_shot_seconds,
            "total": time.perf_counter() - started,
        },
    }
    ensure_finite_mapping(result, record.dataset_id)
    return dm_model, result


def summarize(
    records: Iterable[dict[str, Any]], expected_count: int
) -> dict[str, Any]:
    records = list(records)
    with_reference = [record for record in records if record["reference_available"]]
    summary: dict[str, Any] = {
        "completed_molecules": len(records),
        "expected_molecules": expected_count,
        "complete": len(records) == expected_count,
        "reference_molecules": len(with_reference),
        "mae": {},
    }
    if with_reference:
        for name in (*ENERGY_PROPERTIES, "dipole_magnitude", "O_occ"):
            values = np.asarray(
                [record["errors"][name]["absolute_error"] for record in with_reference],
                dtype=np.float64,
            )
            unit = "dimensionless"
            value = float(values.mean())
            extra = {}
            if name in ENERGY_PROPERTIES:
                unit = "hartree"
                extra["mae_eV"] = value * HARTREE_TO_EV
            elif name == "dipole_magnitude":
                unit = "atomic_unit"
                extra["mae_debye"] = value * AU_DIPOLE_TO_DEBYE
            summary["mae"][name] = {
                "mae": value, "unit": unit, "count": int(values.size), **extra
            }
    delta = np.asarray([record["delta_FP"] for record in records], dtype=np.float64)
    if delta.size:
        summary["mae"]["delta_FP"] = {
            "mae": float(delta.mean()),
            "unit": "dimensionless",
            "count": int(delta.size),
        }
    return summary


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    test_ids = load_test_ids(paths["data_split"])
    validate_split(paths["dataset_dir"], test_ids)
    stored_reference_properties = load_reference_properties(
        paths, args, test_ids
    )
    device = resolve_device(args.device)
    if args.method == "hybrid" and device.type != "cuda":
        raise RuntimeError("The analytic hybrid path requires a CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.method == "hybrid":
            import cupy as cp

            cp.cuda.Device(int(device.index or 0)).use()
    chunk_size = args.chunk_size or 5000
    fixed_parameters = load_fixed_parameters(paths["fixed_dir"])

    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    properties_path = output_dir / "properties.jsonl"
    matrices_path = output_dir / "density_matrices.h5"
    summary_path = output_dir / "summary.json"
    config_path = output_dir / "run_config.json"
    errors_path = output_dir / "errors.jsonl"
    outputs = (properties_path, matrices_path, summary_path, config_path, errors_path)
    if any(path.exists() for path in outputs) and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Outputs already exist in {output_dir}; use --resume or --overwrite"
        )
    if args.overwrite:
        for path in outputs:
            path.unlink(missing_ok=True)

    fixed_hashes = {
        path.name: sha256(path)
        for path in sorted(paths["fixed_dir"].glob("gaussian_params_*.json"))
    }
    if args.basis == "def2-svp":
        reference_configuration = {
            "source": "ref_properties",
            "directory": str(paths["reference_dir"]),
            "properties_path": str(paths["reference_properties"]),
            "properties_sha256": sha256(paths["reference_properties"]),
            "density_matrix_source": "original_def2_svp_dataset",
            "density_matrix_directory": str(paths["dataset_dir"]),
        }
    else:
        reference_h5_stat = paths["reference_h5"].stat()
        reference_configuration = {
            "source": "cross_basis_eval",
            "directory": str(paths["reference_dir"]),
            "run_config_sha256": sha256(paths["reference_config"]),
            "summary_sha256": sha256(paths["reference_summary"]),
            "properties_sha256": sha256(paths["reference_properties"]),
            "density_matrices_size": reference_h5_stat.st_size,
            "density_matrices_mtime_ns": reference_h5_stat.st_mtime_ns,
        }
    configuration = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "dataset": args.dataset,
        "method": args.method,
        "hybrid_fd_step_bohr": (
            HYBRID_FD_STEP_BOHR if args.method == "hybrid" else None
        ),
        "basis": args.basis,
        "grid_level": GRID_LEVEL if args.method == "ad" else None,
        "coarse_grid_level": (
            HYBRID_COARSE_GRID_LEVEL if args.method == "hybrid" else None
        ),
        "global_xc_grid_level": (
            HYBRID_GLOBAL_XC_GRID_LEVEL if args.method == "hybrid" else None
        ),
        "property_grid_level": GRID_LEVEL,
        "hybrid_effective_potential": (
            "J_G^analytic + J_l^0 + V_xc^3[rho_G] + "
            "V_xc^0[rho_G+rho_l] - V_xc^0[rho_G]"
            if args.method == "hybrid"
            else None
        ),
        "gaussian_evaluation": (
            "exact_direct_no_screening_no_fmm" if args.method == "hybrid" else None
        ),
        "xc": args.xc,
        "dataset_dir": str(paths["dataset_dir"]),
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_sha256": sha256(paths["checkpoint"]),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": sha256(paths["data_split"]),
        "fixed_parameter_sha256": fixed_hashes,
        "reference": reference_configuration,
        "device": str(device),
        "chunk_size": chunk_size,
        "ao_chunk_size": args.ao_chunk_size,
        "test_count": len(test_ids),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    identity = (
        "result_schema_version", "dataset", "method", "hybrid_fd_step_bohr",
        "basis", "grid_level", "coarse_grid_level", "global_xc_grid_level",
        "property_grid_level", "hybrid_effective_potential",
        "gaussian_evaluation", "xc",
        "dataset_dir", "checkpoint_sha256", "data_split_sha256",
        "fixed_parameter_sha256", "reference",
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
        config_path.write_text(
            json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        config_path.write_text(
            json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    json_records, json_needs_rewrite = json_completed(properties_path)
    h5_ids = h5_completed(matrices_path)
    completed = set(json_records) & h5_ids
    if set(json_records) != completed or json_needs_rewrite:
        json_records = {
            dataset_id: record
            for dataset_id, record in json_records.items()
            if dataset_id in completed
        }
        rewrite_jsonl(properties_path, json_records.values())
    pending = [dataset_id for dataset_id in test_ids if dataset_id not in completed]
    if args.max_molecules is not None:
        pending = pending[: args.max_molecules]

    print(
        f"Combination: dataset={args.dataset}, method={args.method}, "
        f"basis={args.basis}, "
        + (
            "grid=3"
            if args.method == "ad"
            else "coarse-grid=0, global-XC-grid=3"
        ),
        flush=True,
    )
    print(
        f"Test set: {len(test_ids)} total, {len(completed)} completed, "
        f"{len(pending)} scheduled now",
        flush=True,
    )
    print(
        f"Reference: {reference_configuration['source']} "
        f"({reference_configuration['directory']})",
        flush=True,
    )
    model = (
        load_model(paths["checkpoint"], fixed_parameters, device)
        if pending
        else None
    )
    failures = 0
    for index, record in enumerate(
        iter_records(
            paths["dataset_dir"],
            pending,
            args.basis,
            paths.get("reference_h5"),
            stored_reference_properties,
        ),
        start=1,
    ):
        print(f"[{index}/{len(pending)}] {record.dataset_id}", flush=True)
        try:
            dm, result = evaluate_record(
                record, model, device, args, chunk_size
            )
            # HDF5 first, JSONL second: an interrupted orphan HDF5 group is not
            # considered complete and will be safely overwritten on resume.
            append_density_matrix(
                matrices_path,
                record.dataset_id,
                dm,
                args.basis,
                args.method,
            )
            append_jsonl(properties_path, result)
            json_records[record.dataset_id] = result
            print(
                f"  E={result['prediction']['total_energy']:.10f} Ha, "
                f"Harris={result['prediction']['harris_energy']:.10f} Ha, "
                f"delta_FP={result['delta_FP']:.6g}",
                flush=True,
            )
        except Exception as error:
            failures += 1
            append_error(errors_path, record.dataset_id, error)
            print(
                f"  ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise

    final_records, _ = json_completed(properties_path)
    summary = summarize(final_records.values(), len(test_ids))
    summary["configuration"] = configuration
    write_summary(summary_path, summary)
    print(f"Results: {output_dir}", flush=True)
    if summary["mae"]:
        for name, values in summary["mae"].items():
            suffix = (
                f", {values['mae_eV']:.6g} eV"
                if "mae_eV" in values
                else (
                    f", {values['mae_debye']:.6g} D"
                    if "mae_debye" in values else ""
                )
            )
            print(
                f"  MAE {name}: {values['mae']:.6g} {values['unit']}{suffix}",
                flush=True,
            )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
