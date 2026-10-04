"""Self-contained PaiNN loading and stable automatic-differentiation fields."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from painn_model import DeepHartree, build_model_from_state_dict, normalize_state_dict


ATOMIC_NUMBERS = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35,
}


def load_fixed_parameters(parameter_dir: Path) -> dict[int, dict[str, list[float]]]:
    parameters: dict[int, dict[str, list[float]]] = {}
    for path in sorted(parameter_dir.glob("gaussian_params_*.json")):
        symbol = path.stem.removeprefix("gaussian_params_")
        atomic_number = ATOMIC_NUMBERS.get(symbol)
        if atomic_number is None:
            continue
        values = json.loads(path.read_text(encoding="utf-8"))
        charges = np.asarray(values.get("Q"), dtype=np.float64)
        sigmas = np.asarray(values.get("sigma"), dtype=np.float64)
        if (
            charges.ndim != 1 or charges.size == 0
            or charges.shape != sigmas.shape
            or not np.isfinite(charges).all()
            or not np.isfinite(sigmas).all()
            or np.any(sigmas <= 0.0)
        ):
            raise ValueError(f"Invalid fixed Gaussian parameters: {path}")
        parameters[atomic_number] = {
            "Q": charges.tolist(), "sigma": sigmas.tolist()
        }
    if not parameters:
        raise FileNotFoundError(f"No gaussian_params_*.json under {parameter_dir}")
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


def gaussian_fields(
    grid: torch.Tensor,
    parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    charges, sigmas, centers = parameters
    displacement = grid[:, None, :] - centers[None, :, :]
    distance_sq = displacement.square().sum(dim=-1)
    inv_sigma_sq = sigmas.reciprocal().square()
    gaussian = (
        (inv_sigma_sq / math.pi).pow(1.5)[None, :]
        * torch.exp(-distance_sq * inv_sigma_sq[None, :])
    )
    weighted = gaussian * charges[None, :]
    density = weighted.sum(dim=1)
    gradient = (
        weighted[:, :, None]
        * (-2.0 * inv_sigma_sq)[None, :, None]
        * displacement
    ).sum(dim=1)
    distance = torch.sqrt(distance_sq)
    safe_distance = distance.clamp_min(1.0e-7)
    terms = charges[None, :] * torch.erf(
        safe_distance / sigmas[None, :]
    ) / safe_distance
    zero_limit = 2.0 * charges / (math.sqrt(math.pi) * sigmas)
    terms = torch.where(distance < 1.0e-7, zero_limit[None, :], terms)
    return density, gradient, terms.sum(dim=1)


def encode_molecule(
    model: DeepHartree, mol: Any, device: torch.device
) -> tuple[
    torch.Tensor,
    Mapping[str, object],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    np.ndarray,
]:
    dtype = next(model.parameters()).dtype
    atom_coords = torch.as_tensor(
        np.asarray(mol.atom_coords()), dtype=dtype, device=device
    )
    atom_features = torch.as_tensor(
        np.asarray(mol.atom_charges()), dtype=dtype, device=device
    ).unsqueeze(1)
    edges = build_atom_edges(atom_coords, model.r_cut)
    node_batch = torch.zeros(atom_coords.shape[0], dtype=torch.long, device=device)
    with torch.inference_mode():
        cache = model.encode_atoms(atom_features, atom_coords, edges, node_batch)
        gaussian_parameters = model.get_gaussian_params(cache, atom_coords)

        atomic_numbers = cache["atomic_numbers"]
        learned = cache["learned_charges"]
        atom_electron_charges = []
        for atom_index, atomic_number in enumerate(atomic_numbers.tolist()):
            shell_count = model.num_shells[atomic_number]
            fixed_q, _ = model._get_fixed_params(atomic_number)
            total = learned[atom_index, :shell_count].sum() + fixed_q.sum()
            atom_electron_charges.append(float(total.detach().cpu()))
    return (
        atom_coords,
        cache,
        gaussian_parameters,
        np.asarray(atom_electron_charges, dtype=np.float64),
    )


def ad_chunk(
    model: DeepHartree,
    atom_coords: torch.Tensor,
    cache: Mapping[str, object],
    gaussian_parameters: tuple[torch.Tensor, ...],
    coords: np.ndarray,
    device: torch.device,
    radial_epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dtype = next(model.parameters()).dtype
    grid = torch.as_tensor(coords, dtype=dtype, device=device).requires_grad_(
        True
    )
    edges = build_grid_edges(grid, atom_coords, model.r_cut)
    if edges.shape[1] == 0:
        local_potential = torch.zeros(grid.shape[0], dtype=grid.dtype, device=device)
        local_density = torch.zeros_like(local_potential)
        local_gradient = torch.zeros_like(grid)
    else:
        local_potential = model.evaluate_local_potential(
            cache, atom_coords, grid, edges, radial_epsilon=radial_epsilon
        )
        first = torch.autograd.grad(
            local_potential, grid,
            grad_outputs=torch.ones_like(local_potential),
            create_graph=True, retain_graph=True,
        )[0]
        laplacian = torch.zeros_like(local_potential)
        for axis in range(3):
            second = torch.autograd.grad(
                first[:, axis], grid,
                grad_outputs=torch.ones_like(first[:, axis]),
                create_graph=True, retain_graph=True,
            )[0]
            laplacian = laplacian + second[:, axis]
        local_density = -laplacian / (4.0 * math.pi)
        local_gradient = torch.autograd.grad(
            local_density, grid,
            grad_outputs=torch.ones_like(local_density),
            create_graph=False, retain_graph=False,
        )[0]
    with torch.inference_mode():
        gaussian_density, gaussian_gradient, gaussian_potential = gaussian_fields(
            grid.detach(), gaussian_parameters
        )
        density = local_density.detach() + gaussian_density
        gradient = local_gradient.detach() + gaussian_gradient
        potential = local_potential.detach() + gaussian_potential
    return tuple(
        value.cpu().numpy().astype(np.float64, copy=False)
        for value in (density, gradient, potential)
    )


def is_cuda_oom(error: RuntimeError) -> bool:
    return "out of memory" in str(error).lower() and "cuda" in str(error).lower()


def predict_fields(
    model: DeepHartree,
    mol: Any,
    grid_coords: np.ndarray,
    device: torch.device,
    chunk_size: int,
    radial_epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return rho, grad(rho), Hartree potential, and per-atom electron charge."""
    atom_coords, cache, gaussian_parameters, atom_electron_charges = encode_molecule(
        model, mol, device
    )
    if radial_epsilon <= 0.0:
        raise ValueError("radial_epsilon must be positive for stable third-order AD")
    density = np.empty(len(grid_coords), dtype=np.float64)
    gradient = np.empty((len(grid_coords), 3), dtype=np.float64)
    potential = np.empty(len(grid_coords), dtype=np.float64)
    active_chunk = int(chunk_size)
    start = 0
    while start < len(grid_coords):
        stop = min(start + active_chunk, len(grid_coords))
        try:
            values = ad_chunk(
                model, atom_coords, cache, gaussian_parameters,
                grid_coords[start:stop], device, radial_epsilon,
            )
        except RuntimeError as error:
            if not is_cuda_oom(error) or active_chunk <= 1:
                raise
            active_chunk = max(1, active_chunk // 2)
            torch.cuda.empty_cache()
            print(f"  CUDA OOM: retrying with chunk={active_chunk}", flush=True)
            continue
        density[start:stop], gradient[start:stop], potential[start:stop] = values
        start = stop
    if not all(np.isfinite(value).all() for value in (density, gradient, potential)):
        raise FloatingPointError("Model fields contain NaN or infinity")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return density, gradient, potential, atom_electron_charges
