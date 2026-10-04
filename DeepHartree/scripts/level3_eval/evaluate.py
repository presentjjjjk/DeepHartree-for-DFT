#!/usr/bin/env python3
"""Evaluate a trained DeepHartree PaiNN density model on a saved test split.

This module is self-contained within ``scripts/level3_eval``.  It loads only
the selected dataset's HDF5 records, project-specific fixed Gaussian density
parameters, a checkpoint, and its test split.  It does not import legacy
evaluation scripts or a training entry point.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import torch

from painn_model import (
    DeepHartree,
    build_model_from_state_dict,
    normalize_state_dict,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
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
ATOMIC_NUMBERS = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
}

CSV_FIELDS = (
    "dataset_id",
    "dataset",
    "grid_level",
    "method",
    "n_atoms",
    "expected_electrons",
    "n_grid_points",
    "wnmae",
    "wnmae_per_atom",
    "l1_integral_e",
    "l1_integral_per_atom_e",
    "l2_integral_sqrt_e",
    "l2_integral_per_atom_sqrt_e",
    "grid_mae",
    "grid_rmse",
    "negative_grid_fraction",
    "negative_charge_e",
    "negative_charge_fraction",
    "reference_electrons",
    "predicted_electrons",
    "electron_error_signed_e",
    "electron_error_absolute_e",
    "electron_error_per_atom_e",
    "expected_electron_error_signed_e",
    "expected_electron_error_absolute_e",
    "reference_absolute_integral_e",
    "prediction_absolute_integral_e",
    "elapsed_seconds",
)
SUMMARY_METRICS = CSV_FIELDS[7:-1] + ("elapsed_seconds",)


@dataclass(frozen=True)
class MoleculeRecord:
    dataset_id: str
    mol: Any
    density_matrix: np.ndarray


@dataclass
class Accumulator:
    absolute_weighted: float = 0.0
    squared_weighted: float = 0.0
    absolute_unweighted: float = 0.0
    squared_unweighted: float = 0.0
    reference_electrons: float = 0.0
    predicted_electrons: float = 0.0
    reference_absolute: float = 0.0
    prediction_absolute: float = 0.0
    negative_charge: float = 0.0
    negative_points: int = 0
    grid_points: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one dataset × PySCF grid level × density derivative method."
        )
    )
    parser.add_argument("--dataset", required=True, choices=sorted(PROJECTS))
    parser.add_argument(
        "--grid-level",
        required=True,
        type=int,
        choices=(0, 3),
        help="PySCF DFT grid resolution; this project supports levels 0 and 3.",
    )
    parser.add_argument(
        "--grid-pruning",
        choices=("default", "none"),
        default="default",
        help=(
            "PySCF angular-grid pruning policy. 'default' uses PySCF's "
            "standard NWChem pruning; 'none' evaluates the full unpruned grid."
        ),
    )
    parser.add_argument(
        "--method",
        required=True,
        type=str.lower,
        choices=("ad", "hybrid7"),
        help="AD uses the exact autograd Laplacian; hybrid7 uses a 7-point stencil.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="HDF5 dataset root. Defaults to the dataset-specific environment variable.",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-split", type=Path)
    parser.add_argument(
        "--fixed-parameter-dir",
        type=Path,
        help="Advanced override for project-specific gaussian_params_*.json files.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device such as cuda:0 or cpu; auto prefers CUDA.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5000,
        help=(
            "Maximum model grid points per inference chunk (default: 5000); "
            "CUDA OOM retries automatically reduce it."
        ),
    )
    parser.add_argument(
        "--ao-chunk-size",
        type=int,
        default=20000,
        help="Grid points per PySCF reference-density chunk.",
    )
    parser.add_argument(
        "--fd-step",
        type=float,
        default=0.04,
        help="Hybrid7 central finite-difference step in bohr.",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        help="Evaluate only the first N unfinished test molecules (smoke tests).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to a compatible result CSV and skip completed dataset IDs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs for this combination.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first molecule error instead of logging and continuing.",
    )
    args = parser.parse_args()
    if args.chunk_size < 0:
        parser.error("--chunk-size must be non-negative")
    if args.ao_chunk_size <= 0:
        parser.error("--ao-chunk-size must be positive")
    if args.fd_step <= 0:
        parser.error("--fd-step must be positive")
    if args.max_molecules is not None and args.max_molecules <= 0:
        parser.error("--max-molecules must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    return args


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    project_dir = PROJECTS[args.dataset]
    dataset_dir = args.dataset_dir
    if dataset_dir is None:
        environment_value = os.environ.get(DATASET_ENV[args.dataset])
        dataset_dir = (
            Path(environment_value)
            if environment_value
            else DEFAULT_DATASET_DIRS[args.dataset]
        )
    checkpoint = args.checkpoint or project_dir / "training_results" / "best_model.pth"
    data_split = args.data_split or project_dir / "training_results" / "data_split.json"
    fixed_parameter_dir = (
        args.fixed_parameter_dir or project_dir / "core_density_fitting"
    )
    output_name = f"{args.dataset}_grid{args.grid_level}_{args.method}"
    if args.grid_pruning == "none":
        output_name += "_unpruned"
    output_dir = args.output_dir or SCRIPT_DIR / "results" / output_name
    paths = {
        "project_dir": project_dir,
        "dataset_dir": dataset_dir.expanduser().resolve(),
        "checkpoint": checkpoint.expanduser().resolve(),
        "data_split": data_split.expanduser().resolve(),
        "fixed_parameter_dir": fixed_parameter_dir.expanduser().resolve(),
        "output_dir": output_dir.expanduser().resolve(),
    }
    for name in ("dataset_dir", "checkpoint", "data_split", "fixed_parameter_dir"):
        if not paths[name].exists():
            hint = ""
            if name == "dataset_dir":
                hint = f" (or set {DATASET_ENV[args.dataset]})"
            raise FileNotFoundError(f"{name} does not exist: {paths[name]}{hint}")
    return paths


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_test_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    test_ids = payload.get("test_ids")
    if not isinstance(test_ids, list) or not test_ids:
        raise ValueError(f"{path} must contain a non-empty test_ids list")
    if any(not isinstance(value, str) or "::" not in value for value in test_ids):
        raise ValueError(f"{path} contains malformed test IDs")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{path} contains duplicate test IDs")
    return test_ids


def shard_path(dataset_dir: Path, shard_name: str) -> Path:
    candidates = (dataset_dir / "shards" / shard_name, dataset_dir / shard_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Shard {shard_name!r} was not found under {dataset_dir}. "
        "The selected data_split.json may belong to a different dataset."
    )


def validate_test_split(dataset_dir: Path, test_ids: Iterable[str]) -> None:
    """Fail before GPU work if any split shard is absent from this dataset."""
    shard_names = {dataset_id.split("::", 1)[0] for dataset_id in test_ids}
    missing = []
    for shard_name in sorted(shard_names):
        try:
            shard_path(dataset_dir, shard_name)
        except FileNotFoundError:
            missing.append(shard_name)
            if len(missing) == 5:
                break
    if missing:
        raise FileNotFoundError(
            f"The test split does not match {dataset_dir}; missing shard examples: "
            f"{missing}. Pass the correct --data-split explicitly."
        )


def load_fixed_parameters(parameter_dir: Path) -> dict[int, dict[str, list[float]]]:
    """Load fixed density from the selected dataset project, never the checkpoint."""
    parameters: dict[int, dict[str, list[float]]] = {}
    for path in sorted(parameter_dir.glob("gaussian_params_*.json")):
        symbol = path.stem.removeprefix("gaussian_params_")
        atomic_number = ATOMIC_NUMBERS.get(symbol)
        if atomic_number is None:
            continue
        with path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        charges = np.asarray(values.get("Q"), dtype=np.float64)
        sigmas = np.asarray(values.get("sigma"), dtype=np.float64)
        if (
            charges.ndim != 1
            or charges.size == 0
            or charges.shape != sigmas.shape
            or not np.isfinite(charges).all()
            or not np.isfinite(sigmas).all()
            or np.any(sigmas <= 0.0)
        ):
            raise ValueError(f"Invalid fixed Gaussian parameters: {path}")
        parameters[atomic_number] = {
            "Q": charges.tolist(),
            "sigma": sigmas.tolist(),
        }
    if not parameters:
        raise FileNotFoundError(
            f"No gaussian_params_*.json files found in {parameter_dir}"
        )
    return parameters


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {value}")
    return device


def load_model(
    checkpoint_path: Path,
    fixed_parameters: Mapping[int, Mapping[str, Any]],
    device: torch.device,
) -> DeepHartree:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = normalize_state_dict(checkpoint)
    model = build_model_from_state_dict(state_dict, fixed_parameters)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def decode_hdf_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    return str(value)


def restore_density_matrix(group: Any) -> np.ndarray:
    if "dm" in group:
        density_matrix = np.asarray(group["dm"][...])
    elif "dm_triu" in group:
        shape = tuple(int(value) for value in group.attrs["dm_shape"])
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"Invalid dm_shape: {shape}")
        triangle = np.triu_indices(shape[0])
        density_matrix = np.zeros(shape, dtype=group["dm_triu"].dtype)
        density_matrix[triangle] = group["dm_triu"][...]
        density_matrix = (
            density_matrix + density_matrix.T - np.diag(np.diag(density_matrix))
        )
    else:
        raise KeyError("Molecule has neither dm nor dm_triu")
    if density_matrix.ndim == 3 and density_matrix.shape[0] == 2:
        density_matrix = density_matrix.sum(axis=0)
    if density_matrix.ndim != 2 or density_matrix.shape[0] != density_matrix.shape[1]:
        raise ValueError(f"Unsupported density-matrix shape: {density_matrix.shape}")
    return np.asarray(density_matrix, dtype=np.float64)


def iter_test_molecules(
    dataset_dir: Path, test_ids: Iterable[str]
) -> Iterator[MoleculeRecord]:
    import h5py
    from pyscf import gto

    handles: dict[str, Any] = {}
    try:
        for dataset_id in test_ids:
            shard_name, molecule_id = dataset_id.split("::", 1)
            if shard_name not in handles:
                handles[shard_name] = h5py.File(
                    shard_path(dataset_dir, shard_name), "r"
                )
            handle = handles[shard_name]
            if "molecules" not in handle or molecule_id not in handle["molecules"]:
                raise KeyError(f"Molecule not found in HDF5: {dataset_id}")
            group = handle["molecules"][molecule_id]
            coords = np.asarray(group["coords"][...], dtype=np.float64)
            symbols = [decode_hdf_text(value) for value in group["symbols"][...]]
            basis = decode_hdf_text(group.attrs.get("basis", "def2-svp"))
            charge = int(group.attrs.get("charge", 0))
            spin = int(group.attrs.get("spin", 0))
            unit = decode_hdf_text(group.attrs.get("unit", "Angstrom"))
            cart = bool(group.attrs.get("cart", False))
            atom = "\n".join(
                f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
                for symbol, xyz in zip(symbols, coords)
            )
            mol = gto.M(
                atom=atom,
                basis=basis,
                charge=charge,
                spin=spin,
                unit=unit,
                cart=cart,
                verbose=0,
            )
            density_matrix = restore_density_matrix(group)
            if density_matrix.shape != (mol.nao_nr(), mol.nao_nr()):
                raise ValueError(
                    f"{dataset_id}: DM shape {density_matrix.shape} does not match "
                    f"PySCF AO count {mol.nao_nr()}; check basis/cart metadata"
                )
            yield MoleculeRecord(dataset_id, mol, density_matrix)
    finally:
        for handle in handles.values():
            handle.close()


def build_atom_edges(atom_coords: torch.Tensor, r_cut: float) -> torch.Tensor:
    difference = atom_coords[:, None, :] - atom_coords[None, :, :]
    distance_sq = difference.square().sum(dim=-1)
    upper = torch.triu(distance_sq < r_cut * r_cut, diagonal=1).nonzero()
    if not upper.numel():
        return torch.empty((2, 0), dtype=torch.long, device=atom_coords.device)
    pairs = torch.cat((upper, upper[:, [1, 0]]), dim=0)
    return pairs.T.contiguous()


def build_grid_edges(
    grid_coords: torch.Tensor, atom_coords: torch.Tensor, r_cut: float
) -> torch.Tensor:
    distance_sq = (
        grid_coords[:, None, :] - atom_coords[None, :, :]
    ).square().sum(dim=-1)
    pairs = (distance_sq < r_cut * r_cut).nonzero()
    if not pairs.numel():
        return torch.empty((2, 0), dtype=torch.long, device=grid_coords.device)
    return pairs.T.contiguous()


def gaussian_density(
    grid_coords: torch.Tensor,
    gaussian_parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    charges, sigmas, centers = gaussian_parameters
    distance_sq = (
        grid_coords[:, None, :] - centers[None, :, :]
    ).square().sum(dim=-1)
    normalization = math.pi**1.5 * sigmas.pow(3)
    return (
        charges[None, :]
        * torch.exp(-distance_sq / sigmas[None, :].square())
        / normalization[None, :]
    ).sum(dim=1)


def encode_molecule(
    model: DeepHartree, mol: Any, device: torch.device
) -> tuple[torch.Tensor, dict[str, object], tuple[torch.Tensor, ...]]:
    atom_coords = torch.as_tensor(
        np.asarray(mol.atom_coords()), dtype=torch.float32, device=device
    )
    atom_features = torch.as_tensor(
        np.asarray(mol.atom_charges()), dtype=torch.float32, device=device
    ).unsqueeze(1)
    edge_index = build_atom_edges(atom_coords, model.r_cut)
    node_batch = torch.zeros(atom_coords.shape[0], dtype=torch.long, device=device)
    with torch.inference_mode():
        atom_cache = model.encode_atoms(
            atom_features, atom_coords, edge_index, node_batch
        )
        parameters = model.get_gaussian_params(atom_cache, atom_coords)
    return atom_coords, atom_cache, parameters


def predict_ad(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    atom_cache: Mapping[str, object],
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
        potential = model.evaluate_local_potential(
            atom_cache, atom_coords, grid, edges
        )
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
        prediction = local_density.detach() + gaussian_density(
            grid.detach(), gaussian_parameters
        )
    return prediction.cpu().numpy().astype(np.float64, copy=False)


def predict_hybrid7(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    atom_cache: Mapping[str, object],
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
            atom_cache, atom_coords, expanded, edges
        ).reshape(grid.shape[0], 7)
        center = values[:, 0]
        laplacian = (
            values[:, 1]
            + values[:, 2]
            + values[:, 3]
            + values[:, 4]
            + values[:, 5]
            + values[:, 6]
            - 6.0 * center
        ) / (step * step)
        prediction = -laplacian / (4.0 * math.pi)
        prediction = prediction + gaussian_density(grid, gaussian_parameters)
    return prediction.cpu().numpy().astype(np.float64, copy=False)


def is_cuda_oom(error: RuntimeError) -> bool:
    return "out of memory" in str(error).lower() and "cuda" in str(error).lower()


def reference_density(
    mol: Any,
    density_matrix: np.ndarray,
    grid_coords: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    from pyscf import dft

    result = np.empty(grid_coords.shape[0], dtype=np.float64)
    for start in range(0, grid_coords.shape[0], chunk_size):
        stop = min(start + chunk_size, grid_coords.shape[0])
        ao = dft.numint.eval_ao(mol, grid_coords[start:stop])
        result[start:stop] = dft.numint.eval_rho(
            mol, ao, density_matrix, hermi=1
        )
    return result


def update_accumulator(
    accumulator: Accumulator,
    reference: np.ndarray,
    prediction: np.ndarray,
    weights: np.ndarray,
) -> None:
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Prediction contains NaN or infinity")
    difference = prediction - reference
    # PySCF grid weights are quadrature coefficients and may be negative.
    # Preserve their signs; only the integrands defining the norms are absolute.
    accumulator.absolute_weighted += float(
        np.dot(weights, np.abs(difference))
    )
    accumulator.squared_weighted += float(
        np.dot(weights, difference * difference)
    )
    accumulator.absolute_unweighted += float(np.abs(difference).sum())
    accumulator.squared_unweighted += float(np.square(difference).sum())
    accumulator.reference_electrons += float(np.dot(weights, reference))
    accumulator.predicted_electrons += float(np.dot(weights, prediction))
    accumulator.reference_absolute += float(
        np.dot(weights, np.abs(reference))
    )
    accumulator.prediction_absolute += float(
        np.dot(weights, np.abs(prediction))
    )
    accumulator.negative_charge += float(
        np.dot(weights, np.maximum(-prediction, 0.0))
    )
    accumulator.negative_points += int(np.count_nonzero(prediction < 0.0))
    accumulator.grid_points += int(prediction.size)


def metrics_from_accumulator(
    accumulator: Accumulator,
    record: MoleculeRecord,
    dataset: str,
    grid_level: int,
    method: str,
    elapsed_seconds: float,
) -> dict[str, object]:
    atoms = int(record.mol.natm)
    expected = float(record.mol.nelectron)
    epsilon = np.finfo(np.float64).eps
    wnmae = accumulator.absolute_weighted / max(
        accumulator.reference_absolute, epsilon
    )
    electron_error = accumulator.predicted_electrons - accumulator.reference_electrons
    expected_error = accumulator.predicted_electrons - expected
    l2_integral = math.sqrt(max(accumulator.squared_weighted, 0.0))
    return {
        "dataset_id": record.dataset_id,
        "dataset": dataset,
        "grid_level": grid_level,
        "method": method,
        "n_atoms": atoms,
        "expected_electrons": expected,
        "n_grid_points": accumulator.grid_points,
        "wnmae": wnmae,
        "wnmae_per_atom": wnmae / atoms,
        "l1_integral_e": accumulator.absolute_weighted,
        "l1_integral_per_atom_e": accumulator.absolute_weighted / atoms,
        "l2_integral_sqrt_e": l2_integral,
        "l2_integral_per_atom_sqrt_e": l2_integral / atoms,
        "grid_mae": accumulator.absolute_unweighted / accumulator.grid_points,
        "grid_rmse": math.sqrt(
            accumulator.squared_unweighted / accumulator.grid_points
        ),
        "negative_grid_fraction": accumulator.negative_points
        / accumulator.grid_points,
        "negative_charge_e": accumulator.negative_charge,
        "negative_charge_fraction": accumulator.negative_charge
        / max(accumulator.prediction_absolute, epsilon),
        "reference_electrons": accumulator.reference_electrons,
        "predicted_electrons": accumulator.predicted_electrons,
        "electron_error_signed_e": electron_error,
        "electron_error_absolute_e": abs(electron_error),
        "electron_error_per_atom_e": abs(electron_error) / atoms,
        "expected_electron_error_signed_e": expected_error,
        "expected_electron_error_absolute_e": abs(expected_error),
        "reference_absolute_integral_e": accumulator.reference_absolute,
        "prediction_absolute_integral_e": accumulator.prediction_absolute,
        "elapsed_seconds": elapsed_seconds,
    }


def evaluate_molecule(
    record: MoleculeRecord,
    model: DeepHartree,
    device: torch.device,
    dataset: str,
    grid_level: int,
    grid_pruning: str,
    method: str,
    chunk_size: int,
    ao_chunk_size: int,
    fd_step: float,
) -> dict[str, object]:
    from pyscf import dft

    started = time.perf_counter()
    grids = dft.gen_grid.Grids(record.mol)
    grids.level = grid_level
    if grid_pruning == "none":
        grids.prune = None
    grids.build()
    grid_coords = np.asarray(grids.coords, dtype=np.float64)
    grid_weights = np.asarray(grids.weights, dtype=np.float64)
    target = reference_density(
        record.mol, record.density_matrix, grid_coords, ao_chunk_size
    )
    atom_coords, atom_cache, gaussian_parameters = encode_molecule(
        model, record.mol, device
    )

    accumulator = Accumulator()
    start = 0
    active_chunk = chunk_size
    while start < grid_coords.shape[0]:
        stop = min(start + active_chunk, grid_coords.shape[0])
        try:
            if method == "ad":
                prediction = predict_ad(
                    model,
                    atom_coords,
                    atom_cache,
                    gaussian_parameters,
                    grid_coords[start:stop],
                    device,
                )
            else:
                prediction = predict_hybrid7(
                    model,
                    atom_coords,
                    atom_cache,
                    gaussian_parameters,
                    grid_coords[start:stop],
                    device,
                    fd_step,
                )
        except RuntimeError as error:
            if not is_cuda_oom(error) or active_chunk <= 1:
                raise
            active_chunk = max(1, active_chunk // 2)
            torch.cuda.empty_cache()
            print(
                f"  CUDA OOM: retrying at chunk_size={active_chunk}",
                flush=True,
            )
            continue
        update_accumulator(
            accumulator,
            target[start:stop],
            prediction,
            grid_weights[start:stop],
        )
        start = stop
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics_from_accumulator(
        accumulator,
        record,
        dataset,
        grid_level,
        method,
        time.perf_counter() - started,
    )


def read_completed(csv_path: Path) -> tuple[set[str], list[dict[str, str]]]:
    if not csv_path.is_file():
        return set(), []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(
                f"Existing CSV schema is incompatible with this evaluator: {csv_path}"
            )
        rows = list(reader)
    return {row["dataset_id"] for row in rows}, rows


def append_csv_row(csv_path: Path, row: Mapping[str, object]) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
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


def percentile(values: np.ndarray, level: float) -> float:
    return float(np.percentile(values, level))


def write_summary(
    csv_path: Path,
    output_dir: Path,
    configuration: Mapping[str, object],
    expected_count: int,
    error_count: int,
) -> dict[str, object]:
    _, text_rows = read_completed(csv_path)
    summary: dict[str, object] = {
        "configuration": dict(configuration),
        "expected_test_molecules": expected_count,
        "completed_molecules": len(text_rows),
        "logged_errors": error_count,
        # Error records describe failed attempts.  A later --resume may repair
        # them, so completion is determined by the durable successful rows.
        "complete": len(text_rows) == expected_count,
        "metrics": {},
    }
    for metric in SUMMARY_METRICS:
        values = np.asarray([float(row[metric]) for row in text_rows], dtype=np.float64)
        if values.size:
            summary["metrics"][metric] = {
                "mean": float(values.mean()),
                "mae": float(np.abs(values).mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "median": percentile(values, 50.0),
                "p95": percentile(values, 95.0),
                "max": float(values.max()),
            }

    if text_rows:
        l1 = np.asarray([float(row["l1_integral_e"]) for row in text_rows])
        reference_abs = np.asarray(
            [float(row["reference_absolute_integral_e"]) for row in text_rows]
        )
        point_count = np.asarray(
            [float(row["n_grid_points"]) for row in text_rows]
        )
        grid_mae = np.asarray([float(row["grid_mae"]) for row in text_rows])
        summary["pooled"] = {
            "wnmae": float(l1.sum() / reference_abs.sum()),
            "grid_mae": float(np.dot(grid_mae, point_count) / point_count.sum()),
            "electron_count_mae_e": float(
                np.mean(
                    [float(row["electron_error_absolute_e"]) for row in text_rows]
                )
            ),
            "l1_per_atom_mae_e": float(
                np.mean(
                    [float(row["l1_integral_per_atom_e"]) for row in text_rows]
                )
            ),
        }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    with (output_dir / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = ("metric", "mean", "mae", "std", "median", "p95", "max")
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for metric, statistics in summary["metrics"].items():
            writer.writerow({"metric": metric, **statistics})
    return summary


def count_logged_errors(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    test_ids = load_test_ids(paths["data_split"])
    validate_test_split(paths["dataset_dir"], test_ids)
    fixed_parameters = load_fixed_parameters(paths["fixed_parameter_dir"])
    device = resolve_device(args.device)
    chunk_size = args.chunk_size or 5000

    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "per_molecule_metrics.csv"
    error_path = output_dir / "errors.jsonl"
    config_path = output_dir / "run_config.json"
    existing_outputs = [
        path
        for path in (csv_path, error_path, config_path, output_dir / "summary.json")
        if path.exists()
    ]
    if existing_outputs and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Output already exists in {output_dir}; use --resume or --overwrite"
        )
    if args.overwrite:
        for path in (
            csv_path,
            error_path,
            config_path,
            output_dir / "summary.json",
            output_dir / "summary.csv",
        ):
            path.unlink(missing_ok=True)

    configuration = {
        "dataset": args.dataset,
        "grid_level": args.grid_level,
        "grid_pruning": args.grid_pruning,
        "method": args.method,
        "dataset_dir": str(paths["dataset_dir"]),
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_sha256": file_sha256(paths["checkpoint"]),
        "data_split": str(paths["data_split"]),
        "data_split_sha256": file_sha256(paths["data_split"]),
        "fixed_parameter_dir": str(paths["fixed_parameter_dir"]),
        "fixed_parameter_sha256": {
            path.name: file_sha256(path)
            for path in sorted(paths["fixed_parameter_dir"].glob("gaussian_params_*.json"))
        },
        "fixed_atomic_numbers": sorted(fixed_parameters),
        "device": str(device),
        "chunk_size": chunk_size,
        "ao_chunk_size": args.ao_chunk_size,
        "fd_step_bohr": args.fd_step if args.method == "hybrid7" else None,
        "test_molecule_count": len(test_ids),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.resume and config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        identity_keys = (
            "dataset",
            "grid_level",
            "grid_pruning",
            "method",
            "checkpoint_sha256",
            "data_split_sha256",
            "fixed_parameter_dir",
            "fixed_parameter_sha256",
            "fd_step_bohr",
        )
        mismatches = [
            key for key in identity_keys if previous.get(key) != configuration.get(key)
        ]
        if mismatches:
            raise ValueError(
                f"Cannot resume because run configuration changed: {mismatches}"
            )
        chunk_history = list(previous.get("chunk_size_history", []))
        previous_chunk = previous.get("chunk_size")
        if previous_chunk is not None and previous_chunk not in chunk_history:
            chunk_history.append(previous_chunk)
        if chunk_size not in chunk_history:
            chunk_history.append(chunk_size)
        configuration["chunk_size_history"] = chunk_history
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(configuration, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    else:
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(configuration, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    completed, _ = read_completed(csv_path) if args.resume else (set(), [])
    pending_ids = [dataset_id for dataset_id in test_ids if dataset_id not in completed]
    if args.max_molecules is not None:
        pending_ids = pending_ids[: args.max_molecules]

    print(
        f"Combination: dataset={args.dataset}, grid={args.grid_level}, "
        f"pruning={args.grid_pruning}, method={args.method}",
        flush=True,
    )
    print(f"Checkpoint: {paths['checkpoint']}", flush=True)
    print(
        f"Fixed density parameters: {paths['fixed_parameter_dir']} "
        f"(Z={sorted(fixed_parameters)})",
        flush=True,
    )
    print(
        f"Test molecules: {len(test_ids)} total, {len(completed)} completed, "
        f"{len(pending_ids)} scheduled now",
        flush=True,
    )
    model = load_model(paths["checkpoint"], fixed_parameters, device)
    print(
        f"Model loaded on {device}; network elements={sorted(model.num_shells)}, "
        f"fixed-density elements={list(model.supported_atomic_numbers)}",
        flush=True,
    )

    failures_this_run = 0
    for index, record in enumerate(
        iter_test_molecules(paths["dataset_dir"], pending_ids), start=1
    ):
        print(
            f"[{index}/{len(pending_ids)}] {record.dataset_id}",
            flush=True,
        )
        try:
            row = evaluate_molecule(
                record,
                model,
                device,
                args.dataset,
                args.grid_level,
                args.grid_pruning,
                args.method,
                chunk_size,
                args.ao_chunk_size,
                args.fd_step,
            )
            append_csv_row(csv_path, row)
            print(
                f"  wNMAE={row['wnmae']:.6g}, "
                f"L1/atom={row['l1_integral_per_atom_e']:.6g} e, "
                f"electron |error|={row['electron_error_absolute_e']:.6g} e",
                flush=True,
            )
        except Exception as error:
            failures_this_run += 1
            append_error(error_path, record.dataset_id, error)
            print(
                f"  ERROR {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise

    total_errors = count_logged_errors(error_path)
    summary = write_summary(
        csv_path,
        output_dir,
        configuration,
        len(test_ids),
        total_errors,
    )
    pooled = summary.get("pooled", {})
    print(f"Results: {output_dir}", flush=True)
    if pooled:
        print(
            "Final statistics: "
            f"grid MAE={pooled['grid_mae']:.6g}, "
            f"L1/atom MAE={pooled['l1_per_atom_mae_e']:.6g} e, "
            f"electron-count MAE={pooled['electron_count_mae_e']:.6g} e, "
            f"pooled wNMAE={pooled['wnmae']:.6g}",
            flush=True,
        )
    return 1 if failures_this_run else 0


if __name__ == "__main__":
    raise SystemExit(main())
