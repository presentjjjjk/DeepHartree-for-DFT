#!/usr/bin/env python3
"""Select a hybrid7 finite-difference step against AD on 100 QM9 test molecules."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import torch

from painn_model import DeepHartree, build_model_from_state_dict, normalize_state_dict


SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
PROJECT_DIR = DEEPHARTREE_DIR / "painn_qm9_l1"
DEFAULT_CHECKPOINT = PROJECT_DIR / "training_results" / "best_model.pth"
DEFAULT_SPLIT = PROJECT_DIR / "training_results" / "data_split.json"
DEFAULT_FIXED_DIR = PROJECT_DIR / "core_density_fitting"
DEFAULT_QM9_ARCHIVE = (
    DEEPHARTREE_DIR.parent
    / "pyscf_dataset"
    / "qm9"
    / "raw"
    / "dsgdb9nsd.xyz.tar.bz2"
)
DEFAULT_DATASET_DIR = Path(
    str(Path(__file__).resolve().parents[3] / "pyscf_dataset/qm9_pbe_def2svp_dm_h5")
)
GRID_LEVEL = 3
DEFAULT_STEPS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
QM9_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}

CSV_FIELDS = (
    "dataset_id",
    "step_bohr",
    "wnmae",
    "l1",
    "l2",
)


@dataclass(frozen=True)
class MoleculeGeometry:
    dataset_id: str
    mol: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare hybrid7 steps with exact AD densities on 100 fixed QM9 "
            "test molecules using a PySCF level-3 grid."
        )
    )
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument(
        "--qm9-archive",
        type=Path,
        default=DEFAULT_QM9_ARCHIVE,
        help="QM9 XYZ tar archive used when an HDF5 dataset directory is unavailable.",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--fixed-parameter-dir", type=Path, default=DEFAULT_FIXED_DIR)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument(
        "--steps",
        nargs="+",
        type=float,
        default=list(DEFAULT_STEPS),
        metavar="BOHR",
        help="Hybrid7 step sizes in bohr.",
    )
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--ad-chunk-size",
        type=int,
        default=256,
        help="Maximum original grid points per AD chunk.",
    )
    parser.add_argument(
        "--hybrid-chunk-size",
        type=int,
        default=1024,
        help="Maximum original grid points per hybrid7 chunk.",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        help="Run only the first N unfinished selected molecules for a smoke test.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    if args.ad_chunk_size <= 0 or args.hybrid_chunk_size <= 0:
        parser.error("chunk sizes must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if not args.steps or any(not math.isfinite(step) or step <= 0 for step in args.steps):
        parser.error("all --steps values must be finite and positive")
    if len(set(args.steps)) != len(args.steps):
        parser.error("--steps contains duplicate values")
    args.steps = tuple(sorted(args.steps))
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_paths(args: argparse.Namespace) -> dict[str, Any]:
    dataset_value = args.dataset_dir or os.environ.get("QM9_DATASET_DIR")
    dataset_dir = (
        Path(dataset_value).expanduser().resolve()
        if dataset_value
        else DEFAULT_DATASET_DIR
    )
    archive = args.qm9_archive.expanduser().resolve()
    if dataset_dir.is_dir():
        geometry_source_type = "hdf5"
        geometry_source = dataset_dir
    elif archive.is_file():
        geometry_source_type = "qm9_xyz_archive"
        geometry_source = archive
    else:
        raise FileNotFoundError(
            f"Neither the QM9 HDF5 directory ({dataset_dir}) nor the XYZ archive "
            f"({archive}) exists. Set --dataset-dir, QM9_DATASET_DIR, or "
            "--qm9-archive."
        )
    paths = {
        "geometry_source": geometry_source,
        "checkpoint": args.checkpoint.expanduser().resolve(),
        "data_split": args.data_split.expanduser().resolve(),
        "fixed_parameter_dir": args.fixed_parameter_dir.expanduser().resolve(),
        "output_dir": args.output_dir.expanduser().resolve(),
    }
    for key in ("checkpoint", "data_split", "fixed_parameter_dir"):
        if not paths[key].exists():
            raise FileNotFoundError(f"{key} does not exist: {paths[key]}")
    paths["geometry_source_type"] = geometry_source_type
    return paths


def load_and_select_test_ids(
    split_path: Path, sample_size: int, seed: int
) -> tuple[list[str], int]:
    with split_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    test_ids = payload.get("test_ids")
    if not isinstance(test_ids, list) or not test_ids:
        raise ValueError(f"{split_path} has no non-empty test_ids list")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{split_path} contains duplicate test IDs")
    malformed = [
        value
        for value in test_ids
        if not isinstance(value, str)
        or "::" not in value
        or "::gdb_" not in value
        or not value.split("::", 1)[0].startswith("qm9_")
    ]
    if malformed:
        raise ValueError(
            f"The split is not a valid QM9 split; examples: {malformed[:3]}"
        )
    if sample_size > len(test_ids):
        raise ValueError(
            f"Cannot select {sample_size} molecules from {len(test_ids)} test IDs"
        )
    return random.Random(seed).sample(test_ids, sample_size), len(test_ids)


def shard_path(dataset_dir: Path, shard_name: str) -> Path:
    for candidate in (dataset_dir / "shards" / shard_name, dataset_dir / shard_name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"QM9 shard {shard_name!r} not found under {dataset_dir}")


def validate_selected_ids(
    source_type: str, source_path: Path, dataset_ids: Iterable[str]
) -> None:
    if source_type == "qm9_xyz_archive":
        # The split schema is checked before this point.  Archive membership is
        # checked during the single sequential read in iter_archive_molecules.
        return
    missing = []
    for shard_name in sorted({value.split("::", 1)[0] for value in dataset_ids}):
        try:
            shard_path(source_path, shard_name)
        except FileNotFoundError:
            missing.append(shard_name)
    if missing:
        raise FileNotFoundError(
            f"Selected QM9 test IDs do not match the dataset directory; "
            f"missing shards: {missing}"
        )


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    return str(value)


def iter_hdf_molecules(
    dataset_dir: Path, dataset_ids: Iterable[str]
) -> Iterator[MoleculeGeometry]:
    import h5py
    from pyscf import gto

    handles: dict[str, Any] = {}
    try:
        for dataset_id in dataset_ids:
            shard_name, molecule_id = dataset_id.split("::", 1)
            if shard_name not in handles:
                handles[shard_name] = h5py.File(
                    shard_path(dataset_dir, shard_name), "r"
                )
            handle = handles[shard_name]
            if "molecules" not in handle or molecule_id not in handle["molecules"]:
                raise KeyError(f"Molecule not found: {dataset_id}")
            group = handle["molecules"][molecule_id]
            coords = np.asarray(group["coords"][...], dtype=np.float64)
            symbols = [decode_text(value) for value in group["symbols"][...]]
            if any(symbol not in QM9_ATOMIC_NUMBERS for symbol in symbols):
                raise ValueError(f"Non-QM9 element in {dataset_id}: {symbols}")
            atom = "\n".join(
                f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
                for symbol, xyz in zip(symbols, coords)
            )
            mol = gto.M(
                atom=atom,
                basis=decode_text(group.attrs.get("basis", "def2-svp")),
                charge=int(group.attrs.get("charge", 0)),
                spin=int(group.attrs.get("spin", 0)),
                unit=decode_text(group.attrs.get("unit", "Angstrom")),
                cart=bool(group.attrs.get("cart", False)),
                verbose=0,
            )
            yield MoleculeGeometry(dataset_id, mol)
    finally:
        for handle in handles.values():
            handle.close()


def iter_archive_molecules(
    archive_path: Path, dataset_ids: Iterable[str]
) -> Iterator[MoleculeGeometry]:
    import tarfile
    from pyscf import gto

    ordered_ids = list(dataset_ids)
    member_to_id = {
        f"dsgdb9nsd_{value.split('::', 1)[1].removeprefix('gdb_')}.xyz": value
        for value in ordered_ids
    }
    geometry_text: dict[str, str] = {}
    with tarfile.open(archive_path, "r|bz2") as archive:
        for member in archive:
            dataset_id = member_to_id.get(member.name)
            if dataset_id is None:
                continue
            extracted = archive.extractfile(member)
            if extracted is not None:
                geometry_text[dataset_id] = extracted.read().decode("utf-8")
            if len(geometry_text) == len(member_to_id):
                break
    missing = [value for value in ordered_ids if value not in geometry_text]
    if missing:
        raise FileNotFoundError(
            f"Selected QM9 molecules are absent from {archive_path}: {missing[:5]}"
        )
    for dataset_id in ordered_ids:
        member_name = (
            f"dsgdb9nsd_{dataset_id.split('::', 1)[1].removeprefix('gdb_')}.xyz"
        )
        lines = geometry_text[dataset_id].splitlines()
        atom_count = int(lines[0].strip())
        atom_lines = lines[2 : 2 + atom_count]
        atoms = []
        for line in atom_lines:
            fields = line.split()
            if len(fields) < 4 or fields[0] not in QM9_ATOMIC_NUMBERS:
                raise ValueError(
                    f"Malformed QM9 atom line in {member_name}: {line}"
                )
            atoms.append(
                f"{fields[0]} {fields[1]} {fields[2]} {fields[3]}"
            )
        if len(atoms) != atom_count:
            raise ValueError(f"Incomplete QM9 geometry: {member_name}")
        mol = gto.M(
            atom="\n".join(atoms),
            basis="def2-svp",
            charge=0,
            spin=0,
            unit="Angstrom",
            verbose=0,
        )
        yield MoleculeGeometry(dataset_id, mol)


def iter_molecules(
    source_type: str, source_path: Path, dataset_ids: Iterable[str]
) -> Iterator[MoleculeGeometry]:
    if source_type == "hdf5":
        yield from iter_hdf_molecules(source_path, dataset_ids)
    elif source_type == "qm9_xyz_archive":
        yield from iter_archive_molecules(source_path, dataset_ids)
    else:
        raise ValueError(f"Unknown geometry source type: {source_type}")


def load_fixed_parameters(parameter_dir: Path) -> dict[int, dict[str, list[float]]]:
    parameters = {}
    for symbol, atomic_number in QM9_ATOMIC_NUMBERS.items():
        path = parameter_dir / f"gaussian_params_{symbol}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing QM9 fixed density file: {path}")
        with path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        charges = np.asarray(values.get("Q"), dtype=np.float64)
        sigmas = np.asarray(values.get("sigma"), dtype=np.float64)
        if (
            charges.ndim != 1
            or not charges.size
            or charges.shape != sigmas.shape
            or not np.isfinite(charges).all()
            or not np.isfinite(sigmas).all()
            or np.any(sigmas <= 0)
        ):
            raise ValueError(f"Invalid fixed density parameters: {path}")
        parameters[atomic_number] = {
            "Q": charges.tolist(),
            "sigma": sigmas.tolist(),
        }
    return parameters


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {value}")
    return device


def load_model(
    checkpoint_path: Path,
    fixed_parameters: Mapping[int, Mapping[str, Any]],
    device: torch.device,
) -> DeepHartree:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model_from_state_dict(
        normalize_state_dict(checkpoint), fixed_parameters
    )
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_atom_edges(coords: torch.Tensor, cutoff: float) -> torch.Tensor:
    distance_sq = (coords[:, None, :] - coords[None, :, :]).square().sum(dim=-1)
    pairs = torch.triu(distance_sq < cutoff * cutoff, diagonal=1).nonzero()
    if not pairs.numel():
        return torch.empty((2, 0), dtype=torch.long, device=coords.device)
    return torch.cat((pairs, pairs[:, [1, 0]]), dim=0).T.contiguous()


def build_grid_edges(
    grid: torch.Tensor, atoms: torch.Tensor, cutoff: float
) -> torch.Tensor:
    distance_sq = (grid[:, None, :] - atoms[None, :, :]).square().sum(dim=-1)
    pairs = (distance_sq < cutoff * cutoff).nonzero()
    if not pairs.numel():
        return torch.empty((2, 0), dtype=torch.long, device=grid.device)
    return pairs.T.contiguous()


def gaussian_density(
    grid: torch.Tensor,
    parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    charges, sigmas, centers = parameters
    distance_sq = (grid[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
    return (
        charges[None, :]
        * torch.exp(-distance_sq / sigmas[None, :].square())
        / (math.pi**1.5 * sigmas[None, :].pow(3))
    ).sum(dim=1)


def encode_atoms(
    model: DeepHartree, mol: Any, device: torch.device
) -> tuple[torch.Tensor, Mapping[str, object], tuple[torch.Tensor, ...]]:
    atom_coords = torch.as_tensor(
        np.asarray(mol.atom_coords()), dtype=torch.float32, device=device
    )
    atom_features = torch.as_tensor(
        np.asarray(mol.atom_charges()), dtype=torch.float32, device=device
    ).unsqueeze(1)
    atom_edges = build_atom_edges(atom_coords, model.r_cut)
    node_batch = torch.zeros(atom_coords.shape[0], dtype=torch.long, device=device)
    with torch.inference_mode():
        cache = model.encode_atoms(atom_features, atom_coords, atom_edges, node_batch)
        parameters = model.get_gaussian_params(cache, atom_coords)
    return atom_coords, cache, parameters


def ad_density_chunk(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    gaussian_parameters: tuple[torch.Tensor, ...],
    coords: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    grid = torch.as_tensor(coords, dtype=torch.float32, device=device).requires_grad_(
        True
    )
    edges = build_grid_edges(grid, atom_coords, model.r_cut)
    if edges.shape[1] == 0:
        local_density = torch.zeros(grid.shape[0], dtype=grid.dtype, device=device)
    else:
        potential = model.evaluate_local_potential(cache, atom_coords, grid, edges)
        first = torch.autograd.grad(
            potential,
            grid,
            grad_outputs=torch.ones_like(potential),
            create_graph=True,
            retain_graph=True,
        )[0]
        laplacian = torch.zeros_like(potential)
        for axis in range(3):
            second = torch.autograd.grad(
                first[:, axis],
                grid,
                grad_outputs=torch.ones_like(first[:, axis]),
                create_graph=False,
                retain_graph=axis < 2,
            )[0]
            laplacian = laplacian + second[:, axis]
        local_density = -laplacian / (4.0 * math.pi)
    with torch.inference_mode():
        density = local_density.detach() + gaussian_density(
            grid.detach(), gaussian_parameters
        )
    return density.cpu().numpy().astype(np.float64, copy=False)


def hybrid7_density_chunk(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    gaussian_parameters: tuple[torch.Tensor, ...],
    coords: np.ndarray,
    device: torch.device,
    step: float,
) -> np.ndarray:
    grid = torch.as_tensor(coords, dtype=torch.float32, device=device)
    offsets = grid.new_tensor(
        (
            (0.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, 1.0),
        )
    )
    expanded = (grid[:, None, :] + step * offsets[None, :, :]).reshape(-1, 3)
    with torch.inference_mode():
        edges = build_grid_edges(expanded, atom_coords, model.r_cut)
        values = model.evaluate_local_potential(
            cache, atom_coords, expanded, edges
        ).reshape(grid.shape[0], 7)
        laplacian = (
            values[:, 1]
            + values[:, 2]
            + values[:, 3]
            + values[:, 4]
            + values[:, 5]
            + values[:, 6]
            - 6.0 * values[:, 0]
        ) / (step * step)
        density = -laplacian / (4.0 * math.pi)
        density = density + gaussian_density(grid, gaussian_parameters)
    return density.cpu().numpy().astype(np.float64, copy=False)


def cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "cuda" in message and "out of memory" in message


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict_density(
    method: str,
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    gaussian_parameters: tuple[torch.Tensor, ...],
    grid_coords: np.ndarray,
    device: torch.device,
    chunk_size: int,
    step: float | None = None,
) -> tuple[np.ndarray, float]:
    result = np.empty(grid_coords.shape[0], dtype=np.float64)
    active_chunk = chunk_size
    start = 0
    synchronize(device)
    started = time.perf_counter()
    while start < grid_coords.shape[0]:
        stop = min(start + active_chunk, grid_coords.shape[0])
        try:
            if method == "ad":
                values = ad_density_chunk(
                    model,
                    atom_coords,
                    cache,
                    gaussian_parameters,
                    grid_coords[start:stop],
                    device,
                )
            else:
                if step is None:
                    raise ValueError("hybrid7 requires a finite-difference step")
                values = hybrid7_density_chunk(
                    model,
                    atom_coords,
                    cache,
                    gaussian_parameters,
                    grid_coords[start:stop],
                    device,
                    step,
                )
        except RuntimeError as error:
            if not cuda_oom(error) or active_chunk <= 1:
                raise
            active_chunk = max(1, active_chunk // 2)
            torch.cuda.empty_cache()
            print(
                f"  {method} CUDA OOM; retrying with chunk={active_chunk}",
                flush=True,
            )
            continue
        result[start:stop] = values
        start = stop
    synchronize(device)
    elapsed = time.perf_counter() - started
    if not np.isfinite(result).all():
        raise FloatingPointError(f"{method} density contains NaN or infinity")
    return result, elapsed


def comparison_row(
    geometry: MoleculeGeometry,
    step: float,
    weights: np.ndarray,
    ad_density: np.ndarray,
    hybrid_density: np.ndarray,
) -> dict[str, object]:
    difference = hybrid_density - ad_density
    # Preserve the signs of PySCF's quadrature coefficients.  The absolute
    # values belong to the norm integrands, not to the integration weights.
    l1 = float(np.dot(weights, np.abs(difference)))
    l2 = math.sqrt(float(np.dot(weights, np.square(difference))))
    ad_absolute = float(np.dot(weights, np.abs(ad_density)))
    return {
        "dataset_id": geometry.dataset_id,
        "step_bohr": step,
        "wnmae": l1 / max(ad_absolute, np.finfo(np.float64).eps),
        "l1": l1,
        "l2": l2,
    }


def evaluate_molecule_rows(
    geometry: MoleculeGeometry,
    model: DeepHartree,
    device: torch.device,
    steps: tuple[float, ...],
    ad_chunk_size: int,
    hybrid_chunk_size: int,
) -> Iterator[dict[str, object]]:
    from pyscf import dft

    grids = dft.gen_grid.Grids(geometry.mol)
    grids.level = GRID_LEVEL
    grids.build()
    grid_coords = np.asarray(grids.coords, dtype=np.float64)
    weights = np.asarray(grids.weights, dtype=np.float64)
    atom_coords, cache, gaussian_parameters = encode_atoms(
        model, geometry.mol, device
    )
    ad_density, ad_seconds = predict_density(
        "ad",
        model,
        atom_coords,
        cache,
        gaussian_parameters,
        grid_coords,
        device,
        ad_chunk_size,
    )
    print(
        f"  AD complete: grids={grid_coords.shape[0]}, time={ad_seconds:.3f}s",
        flush=True,
    )
    for step in steps:
        hybrid_density, hybrid_seconds = predict_density(
            "hybrid7",
            model,
            atom_coords,
            cache,
            gaussian_parameters,
            grid_coords,
            device,
            hybrid_chunk_size,
            step,
        )
        row = comparison_row(
            geometry,
            step,
            weights,
            ad_density,
            hybrid_density,
        )
        print(
            f"  hybrid7 step={step:.2f} bohr complete: "
            f"wNMAE={row['wnmae']:.6g}, time={hybrid_seconds:.3f}s",
            flush=True,
        )
        yield row
    if device.type == "cuda":
        torch.cuda.empty_cache()


def step_key(step: float) -> str:
    return format(float(step), ".12g")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Incompatible result schema: {path}")
        return list(reader)


def clean_resume_rows(
    path: Path, expected_steps: set[str]
) -> tuple[list[dict[str, str]], set[str], dict[str, set[str]]]:
    rows = read_rows(path)
    unique: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = step_key(float(row["step_bohr"]))
        if key in expected_steps:
            unique[(row["dataset_id"], key)] = row
    retained = list(unique.values())
    steps_by_id: dict[str, set[str]] = {}
    for row in retained:
        steps_by_id.setdefault(row["dataset_id"], set()).add(
            step_key(float(row["step_bohr"]))
        )
    completed = {
        dataset_id
        for dataset_id, completed_steps in steps_by_id.items()
        if completed_steps == expected_steps
    }
    if retained != rows:
        rewrite_rows(path, retained)
    return retained, completed, steps_by_id


def rewrite_rows(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append_rows(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())


def append_error(path: Path, dataset_id: str, error: BaseException) -> None:
    payload = {
        "dataset_id": dataset_id,
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "error_type": type(error).__name__,
        "message": str(error),
        "traceback": traceback.format_exc(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def summarize(
    rows: list[dict[str, str]],
    steps: tuple[float, ...],
    selected_count: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    summary_rows = []
    for step in steps:
        group = [
            row
            for row in rows
            if step_key(float(row["step_bohr"])) == step_key(step)
        ]
        if not group:
            continue
        wnmae = np.asarray([float(row["wnmae"]) for row in group])
        l1 = np.asarray([float(row["l1"]) for row in group])
        l2 = np.asarray([float(row["l2"]) for row in group])
        summary_row = {
            "step_bohr": step,
            "molecules": len(group),
            "mean_wnmae": float(wnmae.mean()),
            "mean_l1": float(l1.mean()),
            "mean_l2": float(l2.mean()),
        }
        summary_rows.append(summary_row)

    if not summary_rows:
        return [], {
            "status": "unavailable",
            "reason": "No completed molecule-step comparisons",
        }
    ranking = sorted(summary_rows, key=lambda row: row["mean_wnmae"])
    expected_step_keys = {step_key(step) for step in steps}
    steps_by_id: dict[str, set[str]] = {}
    for row in rows:
        steps_by_id.setdefault(row["dataset_id"], set()).add(
            step_key(float(row["step_bohr"]))
        )
    completed = sum(
        completed_steps == expected_step_keys
        for completed_steps in steps_by_id.values()
    )
    recommendation = {
        "status": (
            "final"
            if completed == selected_count and len(summary_rows) == len(steps)
            else "provisional"
        ),
        "recommended_step_bohr": ranking[0]["step_bohr"],
        "selection_criterion": "minimum arithmetic mean wNMAE versus AD",
        "completed_molecules": completed,
        "selected_molecules": selected_count,
        "best_metrics": ranking[0],
        "ranking_by_accuracy": [row["step_bohr"] for row in ranking],
    }
    return summary_rows, recommendation


def write_summary_files(
    output_dir: Path,
    rows: list[dict[str, str]],
    steps: tuple[float, ...],
    selected_count: int,
) -> dict[str, object]:
    summary_rows, recommendation = summarize(rows, steps, selected_count)
    summary_path = output_dir / "step_summary.csv"
    if summary_rows:
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
    else:
        summary_path.unlink(missing_ok=True)
    with (output_dir / "recommendation.json").open("w", encoding="utf-8") as handle:
        json.dump(recommendation, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return recommendation


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    selected_ids, test_count = load_and_select_test_ids(
        paths["data_split"], args.sample_size, args.seed
    )
    validate_selected_ids(
        paths["geometry_source_type"], paths["geometry_source"], selected_ids
    )
    fixed_parameters = load_fixed_parameters(paths["fixed_parameter_dir"])
    device = resolve_device(args.device)

    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "per_molecule_step_metrics.csv"
    config_path = output_dir / "run_config.json"
    ids_path = output_dir / "selected_qm9_test_ids.json"
    error_path = output_dir / "errors.jsonl"
    generated = (
        result_path,
        config_path,
        ids_path,
        error_path,
        output_dir / "step_summary.csv",
        output_dir / "recommendation.json",
    )
    if any(path.exists() for path in generated) and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Outputs already exist in {output_dir}; use --resume or --overwrite"
        )
    if args.overwrite:
        for path in generated:
            path.unlink(missing_ok=True)

    fixed_hashes = {
        path.name: sha256(path)
        for path in sorted(paths["fixed_parameter_dir"].glob("gaussian_params_*.json"))
    }
    configuration = {
        "dataset": "qm9",
        "grid_level": GRID_LEVEL,
        "sample_size": args.sample_size,
        "selection_seed": args.seed,
        "steps_bohr": list(args.steps),
        "geometry_source_type": paths["geometry_source_type"],
        "geometry_source": str(paths["geometry_source"]),
        "geometry_source_sha256": (
            sha256(paths["geometry_source"])
            if paths["geometry_source"].is_file()
            else None
        ),
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_sha256": sha256(paths["checkpoint"]),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": sha256(paths["data_split"]),
        "source_test_count": test_count,
        "selected_ids_sha256": hashlib.sha256(
            "\n".join(selected_ids).encode("utf-8")
        ).hexdigest(),
        "fixed_parameter_dir": str(paths["fixed_parameter_dir"]),
        "fixed_parameter_sha256": fixed_hashes,
        "device": str(device),
        "ad_chunk_size": args.ad_chunk_size,
        "hybrid_chunk_size": args.hybrid_chunk_size,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    identity_keys = (
        "dataset",
        "grid_level",
        "sample_size",
        "selection_seed",
        "steps_bohr",
        "checkpoint_sha256",
        "data_split_sha256",
        "selected_ids_sha256",
        "geometry_source_type",
        "geometry_source_sha256",
        "fixed_parameter_sha256",
    )
    if args.resume and config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        changed = [
            key for key in identity_keys if previous.get(key) != configuration.get(key)
        ]
        if changed:
            raise ValueError(f"Cannot resume because configuration changed: {changed}")
    else:
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(configuration, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        with ids_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset": "qm9",
                    "source_split": str(paths["data_split"]),
                    "source_test_count": test_count,
                    "selection_seed": args.seed,
                    "count": len(selected_ids),
                    "dataset_ids": selected_ids,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
            handle.write("\n")

    expected_steps = {step_key(step) for step in args.steps}
    rows, completed, steps_by_id = (
        clean_resume_rows(result_path, expected_steps)
        if args.resume
        else ([], set(), {})
    )
    pending = [value for value in selected_ids if value not in completed]
    if args.max_molecules is not None:
        pending = pending[: args.max_molecules]

    print(
        f"QM9 hybrid7 step test: level={GRID_LEVEL}, selected={len(selected_ids)}, "
        f"completed={len(completed)}, scheduled={len(pending)}",
        flush=True,
    )
    print(f"Steps (bohr): {list(args.steps)}", flush=True)
    print(f"Checkpoint: {paths['checkpoint']}", flush=True)
    print(
        f"Geometry source: {paths['geometry_source_type']} "
        f"({paths['geometry_source']})",
        flush=True,
    )
    print(f"Device: {device}", flush=True)
    model = load_model(paths["checkpoint"], fixed_parameters, device)

    failures = 0
    for index, geometry in enumerate(
        iter_molecules(
            paths["geometry_source_type"], paths["geometry_source"], pending
        ),
        start=1,
    ):
        print(f"[{index}/{len(pending)}] {geometry.dataset_id}", flush=True)
        try:
            already_done = steps_by_id.get(geometry.dataset_id, set())
            remaining_steps = tuple(
                step for step in args.steps if step_key(step) not in already_done
            )
            for row in evaluate_molecule_rows(
                geometry,
                model,
                device,
                remaining_steps,
                args.ad_chunk_size,
                args.hybrid_chunk_size,
            ):
                append_rows(result_path, (row,))
                rows.append({field: str(row[field]) for field in CSV_FIELDS})
        except Exception as error:
            failures += 1
            append_error(error_path, geometry.dataset_id, error)
            print(
                f"  ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise

    rows = read_rows(result_path)
    recommendation = write_summary_files(
        output_dir, rows, args.steps, len(selected_ids)
    )
    print(f"Results: {output_dir}", flush=True)
    if recommendation.get("recommended_step_bohr") is not None:
        print(
            f"{recommendation['status'].upper()} recommendation: "
            f"step={recommendation['recommended_step_bohr']} bohr; "
            f"mean wNMAE={recommendation['best_metrics']['mean_wnmae']:.6g}",
            flush=True,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
