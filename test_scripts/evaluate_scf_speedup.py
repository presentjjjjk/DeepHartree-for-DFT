import os
import sys
import time
import argparse
import math
import json
import importlib
from pathlib import Path
import numpy as np
import torch
import cupy as cp
from cupyx.scipy.special import erf as cp_erf
from pyscf import gto, dft, scf, df
from scipy.spatial import cKDTree
from pyscf import lib

lib.num_threads(16)

ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIRS = {
    ("painn", "qm9"): ROOT_DIR / "traning_scripts" / "painn_qm9",
    ("painn", "vqm24"): ROOT_DIR / "traning_scripts" / "painn_vqm24",
}
ELEMENT_TO_Z = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35,
}

# OOM-derived lower bounds are retained for the lifetime of a loaded model.
# Batch evaluation can therefore reuse what earlier molecules learned instead
# of repeating the same over-large autograd allocation for every molecule.
_PAINN_AUTOGRAD_OOM_BYTES_PER_GRID = {}


def load_core_density_parameters(project_dir):
    """Load fixed Gaussian parameters only from the selected model project."""
    params_dir = project_dir / "core_density_fitting"
    files = sorted(params_dir.glob("gaussian_params_*.json"))
    if not files:
        raise FileNotFoundError(f"No core-density parameters found in: {params_dir}")

    params = {}
    for path in files:
        symbol = path.stem.removeprefix("gaussian_params_")
        atomic_number = ELEMENT_TO_Z.get(symbol)
        if atomic_number is None:
            continue
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        q = np.asarray(data.get("Q"), dtype=np.float64)
        sigma = np.asarray(data.get("sigma"), dtype=np.float64)
        if q.ndim != 1 or q.size == 0 or q.shape != sigma.shape:
            raise ValueError(
                f"Invalid core-density parameters in {path}: "
                f"Q shape={q.shape}, sigma shape={sigma.shape}"
            )
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError(f"Invalid Gaussian values in core-density file: {path}")
        params[atomic_number] = {"Q": q.tolist(), "sigma": sigma.tolist()}

    print(f"Core density: loaded {len(params)} elements exclusively from {params_dir}")
    return params


def resolve_checkpoint(project_dir, checkpoint_arg):
    """Resolve an explicit checkpoint or discover a weight file in the selected project."""
    if checkpoint_arg:
        checkpoint_path = Path(checkpoint_arg).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_dir / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        try:
            checkpoint_path.relative_to(project_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint must belong to the selected project directory: {project_dir}"
            ) from exc
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        return checkpoint_path

    preferred = [
        project_dir / "best_model.pth",
        project_dir / "training_results" / "best_model.pth",
    ]
    for path in preferred:
        if path.is_file():
            return path

    checkpoints = list(project_dir.glob("checkpoint*.pth"))
    checkpoints.extend((project_dir / "training_results").glob("checkpoint*.pth"))
    if checkpoints:
        return max(checkpoints, key=lambda path: path.stat().st_mtime)
    raise FileNotFoundError(
        f"No best_model.pth or checkpoint*.pth found under {project_dir}. "
        "Pass --checkpoint with a path relative to that project directory."
    )


def extract_checkpoint_state_dict(checkpoint):
    """Accept both training checkpoints and plain best_model.pth state dictionaries."""
    if not isinstance(checkpoint, dict):
        raise TypeError("The checkpoint must contain a PyTorch state dictionary")
    if checkpoint.get("model_state_dict") is not None:
        state_dict = checkpoint["model_state_dict"]
    elif checkpoint.get("best_model_state_dict") is not None:
        state_dict = checkpoint["best_model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("No model state dictionary was found in the checkpoint")
    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
        if torch.is_tensor(value)
    }


def load_selected_model(model_name, project_dir, param, checkpoint_path, device, lebedev_order):
    """Load a PaiNN DeepHartree checkpoint from the selected project."""
    if model_name != "painn":
        raise ValueError("This repository publishes PaiNN models only.")
    module_stem = "painn"
    module_path = project_dir / f"{module_stem}.py"
    unique_name = f"_scf_eval_{project_dir.name}_{module_stem}"
    spec = importlib.util.spec_from_file_location(unique_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import model implementation: {module_path}")
    model_module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(project_dir))
    try:
        spec.loader.exec_module(model_module)
    finally:
        sys.path.pop(0)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = extract_checkpoint_state_dict(checkpoint)
    default_channels = [(64, 128), (128, 128), (128, 64)]
    channels_config = checkpoint.get("channels_config", default_channels)
    model = model_module.DeepHartree(channels_config, param).to(device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(f"Warning: missing checkpoint keys: {incompatible.missing_keys}")
    if incompatible.unexpected_keys:
        print(f"Warning: unexpected checkpoint keys: {incompatible.unexpected_keys}")
    model.eval()
    print(f"Loaded PaiNN weights from: {checkpoint_path}")
    return model
def build_edge_index_from_coords(x, r_cut):
    x_np = x.detach().cpu().numpy()
    tree = cKDTree(x_np)
    pairs = np.array(list(tree.query_pairs(r_cut)), dtype=np.int64)
    if pairs.size == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    ij = torch.from_numpy(pairs).to(x.device)
    edge_index = torch.cat([ij.t(), ij[:, [1, 0]].t()], dim=1).contiguous()
    return edge_index.long()


def build_grid_edge_index(grid_coords, atom_coords, r_cut):
    """Build PaiNN atom-to-grid edges (row 0 is grid, row 1 is atom)."""
    distance_sq = (
        grid_coords.unsqueeze(1) - atom_coords.unsqueeze(0)
    ).square().sum(dim=-1)
    grid_indices, atom_indices = torch.where(distance_sq < r_cut * r_cut)
    if grid_indices.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=grid_coords.device)
    return torch.stack((grid_indices, atom_indices), dim=0).long()


def evaluate_painn_gaussian_fields(grid_t, gaussian_params):
    """Evaluate Gaussian density, its gradient, and Hartree potential analytically."""
    charges, sigmas, centers = gaussian_params
    displacement = grid_t.unsqueeze(1) - centers.unsqueeze(0)
    distance_sq = displacement.square().sum(dim=-1)
    inv_sigma_sq = sigmas.reciprocal().square()
    gaussian = (
        (inv_sigma_sq / math.pi).pow(1.5).unsqueeze(0)
        * torch.exp(-distance_sq * inv_sigma_sq.unsqueeze(0))
    )
    weighted_gaussian = gaussian * charges.unsqueeze(0)
    density = weighted_gaussian.sum(dim=1)
    density_grad = (
        weighted_gaussian.unsqueeze(-1)
        * (-2.0 * inv_sigma_sq).view(1, -1, 1)
        * displacement
    ).sum(dim=1)

    distance = torch.sqrt(distance_sq)
    safe_distance = distance.clamp_min(1e-7)
    potential_terms = charges.unsqueeze(0) * torch.erf(
        safe_distance / sigmas.unsqueeze(0)
    ) / safe_distance
    zero_limit = 2.0 * charges / (math.sqrt(math.pi) * sigmas)
    potential_terms = torch.where(
        distance < 1e-7, zero_limit.unsqueeze(0), potential_terms
    )
    return density, density_grad, potential_terms.sum(dim=1)


def painn_cuda_memory_budget(device, memory_fraction=0.8):
    """Return PyTorch-usable CUDA bytes while retaining a safety margin."""
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    # CUDA reports blocks held by PyTorch's caching allocator as unavailable,
    # although PyTorch can reuse them for the next chunk.
    reclaimable_bytes = max(
        torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device),
        0,
    )
    usable_bytes = free_bytes + reclaimable_bytes
    reserve_bytes = max(256 * 1024**2, int(total_bytes * 0.05))
    budget_bytes = max(int(usable_bytes * memory_fraction) - reserve_bytes, 1)
    return budget_bytes, free_bytes, total_bytes


def is_cuda_oom(error):
    oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
    return (
        (oom_type and isinstance(error, oom_type))
        or "out of memory" in str(error).lower()
    )


def compute_painn_fields(
    model, charges_t, coords_t, edge_index, grid_coords, device, chunk_size=0,
    return_gaussian_params=False, report_chunks=True,
):
    """Combine PaiNN fields using chunks adapted to currently available VRAM.

    On CUDA, ``chunk_size`` is an optional upper bound. A value of zero or
    ``None`` lets the routine use all memory considered safe. The first small
    probe measures the model's actual higher-derivative memory per grid point;
    subsequent chunks grow by at most 2x and are sized from the remaining CUDA
    memory. CUDA OOMs are retried with progressively smaller chunks, and their
    conservative memory estimate is reused by later molecules evaluated with
    the same loaded model. On CPU, a positive chunk size is used directly and
    otherwise falls back to 2048 points. Reusable autograd allocations are
    retained between chunks and released after the complete PaiNN phase by
    ``clear_painn_cuda_cache``.
    """
    if chunk_size is not None and chunk_size < 0:
        raise ValueError("chunk_size must be non-negative or None")

    device = torch.device(device)
    use_adaptive_cuda = device.type == "cuda"
    chunk_limit = int(chunk_size) if chunk_size else None
    cpu_chunk_size = chunk_limit or 2048

    node_batch = torch.zeros(coords_t.shape[0], dtype=torch.long, device=device)
    encode_atoms = getattr(model, "encode_atoms", None)
    evaluate_local_potential = getattr(model, "evaluate_local_potential", None)
    get_gaussian_params = getattr(model, "get_gaussian_params", None)
    if not all(callable(method) for method in (
        encode_atoms, evaluate_local_potential, get_gaussian_params
    )):
        raise AttributeError(
            "PaiNN must expose encode_atoms(), evaluate_local_potential(), and "
            "get_gaussian_params() for cached grid inference"
        )
    with torch.no_grad():
        atom_cache = encode_atoms(charges_t, coords_t, edge_index, node_batch)
        gaussian_params = get_gaussian_params(atom_cache, coords_t)

    def evaluate_chunk(start, stop):
        """Evaluate one chunk and report its incremental PyTorch peak memory."""
        if use_adaptive_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            allocated_before = torch.cuda.memory_allocated(device)

        grid_t = torch.as_tensor(
            grid_coords[start:stop], dtype=torch.float32, device=device
        ).detach().requires_grad_(True)
        grid_edge_index = build_grid_edge_index(grid_t, coords_t, model.r_cut)
        local_v_h_t = evaluate_local_potential(
            atom_cache, coords_t, grid_t, grid_edge_index
        )
        if grid_edge_index.shape[1] == 0:
            # With no atom-to-grid edges, the local potential is independent of
            # grid coordinates. Its Laplacian and density gradient are zero;
            # the analytical Gaussian density/gradient/potential remain below.
            local_rho_t = torch.zeros_like(local_v_h_t)
            local_grad_rho_t = torch.zeros(
                (grid_t.shape[0], 3), dtype=grid_t.dtype, device=grid_t.device
            )
        else:
            first_derivatives = torch.autograd.grad(
                local_v_h_t, grid_t, grad_outputs=torch.ones_like(local_v_h_t),
                create_graph=True, retain_graph=True,
            )[0]

            laplacian = torch.zeros_like(local_v_h_t)
            for axis in range(3):
                second_derivatives = torch.autograd.grad(
                    first_derivatives[:, axis], grid_t,
                    grad_outputs=torch.ones_like(first_derivatives[:, axis]),
                    create_graph=True, retain_graph=True,
                )[0]
                laplacian = laplacian + second_derivatives[:, axis]
            local_rho_t = laplacian / (-4.0 * math.pi)
            local_grad_rho_t = torch.autograd.grad(
                local_rho_t, grid_t, grad_outputs=torch.ones_like(local_rho_t),
                create_graph=False, retain_graph=False,
            )[0]

        gaussian_density_t, gaussian_grad_t, gaussian_v_h_t = (
            evaluate_painn_gaussian_fields(
                grid_t.detach(), gaussian_params
            )
        )
        rho_t = local_rho_t.detach() + gaussian_density_t
        grad_rho_t = local_grad_rho_t.detach() + gaussian_grad_t
        v_h_t = local_v_h_t.detach() + gaussian_v_h_t

        result = (
            rho_t.cpu().numpy(),
            grad_rho_t.cpu().numpy(),
            v_h_t.cpu().numpy(),
        )
        peak_increment = 0
        if use_adaptive_cuda:
            torch.cuda.synchronize(device)
            peak_increment = max(
                torch.cuda.max_memory_allocated(device) - allocated_before, 1
            )
        return result, peak_increment

    rho_parts, grad_parts, v_h_parts = [], [], []
    total_grids = len(grid_coords)
    start = 0
    memory_profile_key = None
    oom_bytes_floor = 0.0
    if use_adaptive_cuda:
        device_index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        memory_profile_key = (id(model), device_index)
        oom_bytes_floor = _PAINN_AUTOGRAD_OOM_BYTES_PER_GRID.get(
            memory_profile_key, 0.0
        )
    bytes_per_grid = oom_bytes_floor or None
    retry_size = None
    last_reported_chunk_size = None
    last_successful_chunk_size = None

    while start < total_grids:
        remaining = total_grids - start
        if use_adaptive_cuda:
            budget_bytes, free_bytes, total_bytes = painn_cuda_memory_budget(device)
            if retry_size is not None:
                current_chunk_size = min(retry_size, remaining)
            elif bytes_per_grid is None:
                # A deliberately small first batch provides a safe empirical
                # estimate even for the third derivatives used by PaiNN.
                current_chunk_size = min(128, remaining)
            else:
                estimated_size = max(1, int(budget_bytes // bytes_per_grid))
                if last_successful_chunk_size is None:
                    # A retained OOM profile from an earlier molecule is
                    # already conservative and can be reused immediately.
                    current_chunk_size = min(estimated_size, remaining)
                else:
                    # Small probes under-estimate high-order graph growth.
                    # Approach the estimated limit gradually instead of
                    # jumping directly from 128 to tens of thousands.
                    growth_limit = max(
                        128, 2 * last_successful_chunk_size
                    )
                    current_chunk_size = min(
                        estimated_size, growth_limit, remaining
                    )
            if chunk_limit is not None:
                current_chunk_size = min(current_chunk_size, chunk_limit)

            if current_chunk_size != last_reported_chunk_size:
                if report_chunks:
                    print(
                        "PaiNN adaptive chunk: "
                        f"{current_chunk_size} grid points "
                        f"(CUDA free {free_bytes / 1024**3:.2f}/"
                        f"{total_bytes / 1024**3:.2f} GiB)"
                    )
                last_reported_chunk_size = current_chunk_size
        else:
            current_chunk_size = min(cpu_chunk_size, remaining)

        stop = start + current_chunk_size
        try:
            (rho_part, grad_part, v_h_part), peak_increment = evaluate_chunk(
                start, stop
            )
        except RuntimeError as error:
            if not use_adaptive_cuda or not is_cuda_oom(error):
                raise
            if current_chunk_size <= 1:
                raise RuntimeError(
                    "PaiNN inference ran out of CUDA memory even with a "
                    "single grid point. Free GPU memory or use --cpu."
                ) from error
            retry_size = max(1, current_chunk_size // 2)
            # Preserve what the failed allocation taught us. Without this
            # lower bound, the next spatial range could choose the same
            # over-large size again even after the immediate retry succeeds.
            oom_estimate = 2.0 * budget_bytes / current_chunk_size
            bytes_per_grid = max(
                bytes_per_grid or 0,
                oom_estimate,
            )
            oom_bytes_floor = max(oom_bytes_floor, oom_estimate)
            _PAINN_AUTOGRAD_OOM_BYTES_PER_GRID[memory_profile_key] = max(
                _PAINN_AUTOGRAD_OOM_BYTES_PER_GRID.get(memory_profile_key, 0.0),
                oom_bytes_floor,
            )
            error.__traceback__ = None
            torch.cuda.empty_cache()
            print(
                "PaiNN CUDA OOM: retrying the same grid range with "
                f"{retry_size} points."
            )
            continue

        rho_parts.append(rho_part)
        grad_parts.append(grad_part)
        v_h_parts.append(v_h_part)
        if use_adaptive_cuda:
            measured_bytes_per_grid = peak_increment / current_chunk_size
            conservative_measurement = measured_bytes_per_grid * 1.25
            if bytes_per_grid is None:
                bytes_per_grid = conservative_measurement
            else:
                # The small probe contains proportionally more fixed graph
                # overhead, so allow that estimate to decay as larger chunks
                # provide better measurements. The slow decay still protects
                # against changes in atom-to-grid edge density.
                bytes_per_grid = max(
                    conservative_measurement,
                    bytes_per_grid * 0.75,
                    oom_bytes_floor,
                )
            last_successful_chunk_size = current_chunk_size
        retry_size = None
        start = stop

    fields = (
        np.concatenate(rho_parts).astype(np.float64),
        np.concatenate(grad_parts).astype(np.float64),
        np.concatenate(v_h_parts).astype(np.float64),
    )
    if not return_gaussian_params:
        return fields

    gaussian_charges, _sigmas, gaussian_centers = gaussian_params
    return (
        *fields,
        gaussian_charges.detach().cpu().numpy().astype(np.float64),
        gaussian_centers.detach().cpu().numpy().astype(np.float64),
    )


def _build_painn_fd7_stencil(device, dtype):
    """Return the seven offsets for a central-difference Laplacian."""
    offsets = [(0, 0, 0)]
    for axis in range(3):
        for sign in (-1, 1):
            offset = [0, 0, 0]
            offset[axis] = sign
            offsets.append(tuple(offset))
    index = {offset: position for position, offset in enumerate(offsets)}
    return torch.tensor(offsets, dtype=dtype, device=device), index


def _painn_fd7_density(values, index, step):
    """Compute local density from seven local-potential samples."""
    center = values[:, index[(0, 0, 0)]]
    laplacian = torch.zeros_like(center)
    for axis in range(3):
        plus = [0, 0, 0]
        minus = [0, 0, 0]
        plus[axis] = 1
        minus[axis] = -1
        laplacian = laplacian + (
            values[:, index[tuple(plus)]]
            - 2.0 * center
            + values[:, index[tuple(minus)]]
        ) / (step * step)
    return -laplacian / (4.0 * math.pi), center


def _run_painn_hybrid7_chunks(
    total_grids, device, chunk_limit, evaluate_chunk, report_chunks=True
):
    """Run hybrid7 chunks using PaiNN's adaptive CUDA memory policy."""
    device = torch.device(device)
    if chunk_limit is not None and chunk_limit < 0:
        raise ValueError("hybrid7 chunk limit must be non-negative or None")
    chunk_limit = int(chunk_limit) if chunk_limit else None

    if device.type != "cuda":
        cpu_chunk_size = chunk_limit or 512
        for start in range(0, total_grids, cpu_chunk_size):
            evaluate_chunk(start, min(start + cpu_chunk_size, total_grids))
        return

    start = 0
    bytes_per_grid = None
    retry_size = None
    last_reported_size = None
    last_successful_size = None

    while start < total_grids:
        remaining = total_grids - start
        budget_bytes, free_bytes, total_bytes = painn_cuda_memory_budget(device)
        if retry_size is not None:
            current_size = min(retry_size, remaining)
        elif bytes_per_grid is None:
            current_size = min(128, remaining)
        else:
            estimated_size = max(1, int(budget_bytes // bytes_per_grid))
            growth_limit = max(128, 2 * (last_successful_size or 128))
            current_size = min(estimated_size, growth_limit, remaining)
        if chunk_limit is not None:
            current_size = min(current_size, chunk_limit)

        if current_size != last_reported_size:
            if report_chunks:
                print(
                    f"PaiNN hybrid7 adaptive chunk: {current_size} grid points "
                    f"(CUDA free {free_bytes / 1024**3:.2f}/"
                    f"{total_bytes / 1024**3:.2f} GiB)"
                )
            last_reported_size = current_size

        stop = start + current_size
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before = torch.cuda.memory_allocated(device)
        try:
            evaluate_chunk(start, stop)
            torch.cuda.synchronize(device)
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            if current_size <= 1:
                raise RuntimeError(
                    "PaiNN hybrid7 ran out of CUDA memory with one grid "
                    "point. Free GPU memory or run PaiNN on the CPU."
                ) from error
            retry_size = max(1, current_size // 2)
            bytes_per_grid = max(
                bytes_per_grid or 0,
                2.0 * budget_bytes / current_size,
            )
            error.__traceback__ = None
            torch.cuda.empty_cache()
            print(
                "PaiNN hybrid7 CUDA OOM: retrying the same grid range with "
                f"{retry_size} points."
            )
            continue

        peak_increment = max(
            torch.cuda.max_memory_allocated(device) - allocated_before, 1
        )
        conservative_bytes_per_grid = 1.25 * peak_increment / current_size
        if bytes_per_grid is None:
            bytes_per_grid = conservative_bytes_per_grid
        else:
            bytes_per_grid = max(
                conservative_bytes_per_grid,
                bytes_per_grid * 0.75,
            )

        # Expanded atom-to-grid edge shapes vary spatially. Release cached
        # blocks after each batch so they do not accumulate across the grid.
        torch.cuda.empty_cache()
        retry_size = None
        last_successful_size = current_size
        start = stop


def compute_painn_hybrid7_fields(
    model,
    charges_t,
    coords_t,
    edge_index,
    grid_coords,
    device,
    chunk_size=0,
    step=0.04,
    report_chunks=True,
):
    """Compute PaiNN fields with a 7-point Laplacian and one first VJP.

    This approximates the local density with a central finite difference and
    obtains its gradient with first-order autograd. It avoids the second- and
    third-order reverse-mode derivatives used by :func:`compute_painn_fields`.
    ``chunk_size`` is an optional maximum number of original grid points per
    batch; zero selects a fully adaptive CUDA batch size.
    """
    if chunk_size is not None and chunk_size < 0:
        raise ValueError("chunk_size must be non-negative or None")
    if step <= 0.0:
        raise ValueError("hybrid7 finite-difference step must be positive")

    device = torch.device(device)
    offsets, stencil_index = _build_painn_fd7_stencil(
        device, coords_t.dtype
    )
    node_batch = torch.zeros(
        coords_t.shape[0], dtype=torch.long, device=device
    )
    with torch.inference_mode():
        atom_cache = model.encode_atoms(
            charges_t, coords_t, edge_index, node_batch
        )
        gaussian_params = model.get_gaussian_params(atom_cache, coords_t)

    rho_parts, grad_parts, potential_parts = [], [], []

    def evaluate_chunk(start, stop):
        base_grid = torch.as_tensor(
            grid_coords[start:stop], dtype=torch.float32, device=device
        ).detach().requires_grad_(True)
        expanded_grid = (
            base_grid.unsqueeze(1) + float(step) * offsets.unsqueeze(0)
        ).reshape(-1, 3)

        expanded_edges = build_grid_edge_index(
            expanded_grid, coords_t, model.r_cut
        )
        expanded_potential = model.evaluate_local_potential(
            atom_cache, coords_t, expanded_grid, expanded_edges
        ).reshape(base_grid.shape[0], offsets.shape[0])
        local_rho, local_potential = _painn_fd7_density(
            expanded_potential, stencil_index, float(step)
        )
        if expanded_edges.shape[1] == 0:
            local_grad = torch.zeros_like(base_grid)
        else:
            local_grad = torch.autograd.grad(
                local_rho,
                base_grid,
                grad_outputs=torch.ones_like(local_rho),
                create_graph=False,
                retain_graph=False,
            )[0]

        with torch.inference_mode():
            gaussian_rho, gaussian_grad, gaussian_potential = (
                evaluate_painn_gaussian_fields(
                    base_grid.detach(), gaussian_params
                )
            )
            rho_parts.append(
                (local_rho.detach() + gaussian_rho).cpu().numpy()
            )
            grad_parts.append(
                (local_grad.detach() + gaussian_grad).cpu().numpy()
            )
            potential_parts.append(
                (local_potential.detach() + gaussian_potential).cpu().numpy()
            )

    _run_painn_hybrid7_chunks(
        len(grid_coords), device, chunk_size, evaluate_chunk,
        report_chunks=report_chunks,
    )
    return (
        np.concatenate(rho_parts).astype(np.float64),
        np.concatenate(grad_parts).astype(np.float64),
        np.concatenate(potential_parts).astype(np.float64),
    )


def clear_painn_cuda_cache(device):
    """Release PyTorch VRAM once a complete PaiNN inference phase has ended."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

def track_scf_iterations(mf):
    original_get_fock = mf.get_fock
    mf.tracked_cycles = 0
    def tracked_get_fock(*args, **kwargs):
        if len(args) > 4:
            cycle = args[4]
            if isinstance(cycle, int) and cycle >= 0:
                mf.tracked_cycles = max(mf.tracked_cycles, cycle + 1)
        elif 'cycle' in kwargs:
            cycle = kwargs['cycle']
            if isinstance(cycle, int) and cycle >= 0:
                mf.tracked_cycles = max(mf.tracked_cycles, cycle + 1)
        return original_get_fock(*args, **kwargs)
    mf.get_fock = tracked_get_fock

def get_iterations(mf):
    if hasattr(mf, 'tracked_cycles') and mf.tracked_cycles > 0:
        return mf.tracked_cycles
    if hasattr(mf, 'cycles') and mf.cycles > 0:
        return mf.cycles
    return getattr(mf, 'cycles', 0)

def read_xyz_file(filepath):
    """Read an XYZ file, parsing number of atoms, charge/spin from the comment line, and coordinates."""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    num_atoms = int(lines[0].strip())
    comment = lines[1].strip()
    
    # Parse charge and spin from comment line if available (e.g., "charge=0 spin=0 ...")
    charge = 0
    spin = 0
    smiles = None
    for token in comment.split():
        if '=' in token:
            k, v = token.split('=', 1)
            if k.lower() == 'charge':
                charge = int(v)
            elif k.lower() == 'spin':
                spin = int(v)
            elif k.lower() == 'smiles':
                smiles = v
                
    atoms = []
    for line in lines[2:2+num_atoms]:
        parts = line.strip().split()
        if not parts:
            continue
        symbol = parts[0]
        x = float(parts[1])
        y = float(parts[2])
        z = float(parts[3])
        atoms.append((symbol, (x, y, z)))
    return atoms, charge, spin, smiles

def smiles_to_atoms_rdkit(smiles, num_confs=50):
    """Generate 3D conformations and return atoms list for PySCF"""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    print(f"Generating 3D coordinates from SMILES: {smiles}")
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=AllChem.ETKDGv3())
    res = AllChem.MMFFOptimizeMoleculeConfs(mol)
    energies = [r[1] for r in res]
    best_idx = int(np.argmin(energies))
    conf = mol.GetConformer(best_idx)
    atoms = []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        symbol = mol.GetAtomWithIdx(i).GetSymbol()
        atoms.append((symbol, (pos.x, pos.y, pos.z)))
    return atoms

def get_charge_and_spin_rdkit(smiles):
    """Retrieve charge and spin multiplicity from SMILES"""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    charge = Chem.GetFormalCharge(mol)
    num_radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    spin = num_radicals
    return charge, spin

def generate_grid_points(mol, grid_level=3):
    """Generate DFT grids on the GPU"""
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    return grids.coords, grids.weights

def build_auxmol_fast(centers, alphas):
    N = len(alphas)
    mol = gto.Mole()
    mol.title = 'auxmol'
    mol.verbose = 0
    
    # Construct _atm, _bas, _env directly in numpy to bypass gto.M CPU parsing overhead
    env_size = 20 + 6 * N
    _env = np.zeros(env_size, dtype=np.float64)
    
    coord_start = 20
    _env[coord_start : coord_start + 3*N] = centers.ravel()
    
    nuc_start = coord_start + 3*N
    
    exp_start = nuc_start + N
    _env[exp_start : exp_start + N] = alphas
    
    coeff_start = exp_start + N
    norms = gto.gto_norm(0, alphas)
    _env[coeff_start : coeff_start + N] = norms
    
    _atm = np.zeros((N, 6), dtype=np.int32)
    _atm[:, 1] = coord_start + 3 * np.arange(N)
    _atm[:, 2] = 1
    _atm[:, 3] = nuc_start + np.arange(N)
    
    _bas = np.zeros((N, 8), dtype=np.int32)
    _bas[:, 0] = np.arange(N)
    _bas[:, 2] = 1
    _bas[:, 3] = 1
    _bas[:, 5] = exp_start + np.arange(N)
    _bas[:, 6] = coeff_start + np.arange(N)
    
    mol._atm = _atm
    mol._bas = _bas
    mol._env = _env
    mol._built = True
    return mol

def density_to_dm(mol, coords, weights, v_H, rho, grad_rho, xc='pbe',
                  analytical_j=False, gaussian_params=None,
                  return_mo_data=False):
    """
    Build a density matrix and orbital energies by one-shot diagonalization.

    Returns ``(dm, (homo, lumo, gap), timings)``.  When
    ``return_mo_data=True``, the complete AO-basis molecular-orbital result is
    appended as ``(orbital_energies, mo_coefficients)``.  The opt-in form keeps
    the historical three-value return contract unchanged for existing callers.
    """
    nelec = mol.nelectron
    nocc = nelec // 2
    nao = mol.nao_nr()
    n_grids = len(coords)
    
    from pyscf import scf

    h_core = scf.hf.get_hcore(mol)
    s_ovlp = mol.intor('int1e_ovlp')
    
    t_j_start = time.time()
    # Optional 3-center analytical J matrix computation
    if analytical_j and gaussian_params is not None:
        Q_all, alpha_all, center_all = gaussian_params
        
        # Convert GNN coefficient Q_P to normalized orbital coefficient C_P
        C_all = Q_all * (alpha_all / (2.0 * math.pi))**0.75
        C_cp = cp.asarray(C_all)
        
        # Clear PyTorch CUDA cache and free CuPy memory pool blocks to avoid OOM
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
        
        # Determine aux_batch_size adaptively based on available GPU memory (allocating up to 20% of free memory)
        # We account for get_int3c2e returning uncompressed shape [aux_batch, nao, nao] and copying it during sorting.
        free_mem, _ = cp.cuda.Device(0).mem_info
        allowed_mem = free_mem * 0.20
        aux_batch_size = max(1, int(allowed_mem // (2 * nao * nao * 8)))
        J_anal_cp = cp.zeros((nao, nao), dtype=cp.float64)
        
        from gpu4pyscf.df.int3c2e import get_int3c2e
        for p0 in range(0, len(center_all), aux_batch_size):
            p1 = min(p0 + aux_batch_size, len(center_all))
            
            center_batch = center_all[p0:p1]
            alpha_batch = alpha_all[p0:p1]
            C_batch = C_cp[p0:p1]
            
            # Programmatically construct mini-auxmol instantly, bypassing all gto.M CPU parsing overhead
            auxmol_batch = build_auxmol_fast(center_batch, alpha_batch)
            
            # Compute 3-center integrals on GPU with relaxed tolerance for initial guess screening
            eri3c_batch_cp = get_int3c2e(mol, auxmol_batch, aosym=True, direct_scf_tol=1e-7)
            
            # Contract on GPU: [nao * nao, naux_batch] x [naux_batch] -> [nao * nao]
            eri_flat = eri3c_batch_cp.reshape(-1, p1 - p0)
            J_flat = cp.dot(eri_flat, C_batch)
            J_anal_cp += J_flat.reshape(nao, nao)
            
            # Clean loop memory
            del eri3c_batch_cp, J_flat, auxmol_batch
            
        J_anal = J_anal_cp.get()
        
        del J_anal_cp
        cp.get_default_memory_pool().free_all_blocks()
            
        # Set v_H to 0 for numerical integration of the rest (V_xc)
        v_H_for_grid = np.zeros(n_grids)
    else:
        J_anal = None
        v_H_for_grid = v_H
    time_j = time.time() - t_j_start
        
    t_xc_start = time.time()
    # 1. Setup Grids and NumInt on GPU
    from gpu4pyscf.dft import Grids
    from gpu4pyscf.dft.numint import NumInt, add_sparse, _scale_ao
    from gpu4pyscf.lib.cupy_helper import transpose_sum, eigh
    
    grids = Grids(mol)
    grids.coords = cp.asarray(coords)
    grids.weights = cp.asarray(weights)
    
    gpu_ni = NumInt().build(mol, grids)
    xctype = gpu_ni._xc_type(xc)
    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1
        
    comp = (ao_deriv+1)*(ao_deriv+2)*(ao_deriv+3)//6
    rho_gpu = cp.zeros((comp, n_grids), dtype=cp.float64)
    rho_gpu[0] = cp.asarray(rho)
    if ao_deriv > 0:
        rho_gpu[1:4] = cp.asarray(grad_rho).T
        
    # Evaluate XC effective potential directly on GPU
    exc, vxc = gpu_ni.eval_xc_eff(xc, rho_gpu, deriv=1, xctype=xctype)[:2]
    vxc = cp.asarray(vxc, order='C')
    
    # Add Hartree potential to the local potential component (vxc[0])
    vxc[0] += cp.asarray(v_H_for_grid)
    
    # Construct wv = vxc * weights
    wv = vxc * cp.asarray(weights)
    if xctype == 'GGA':
        wv[0] *= 0.5
        
    # 2. Integrate V_eff matrix on GPU using block loop with AO screening
    opt = gpu_ni.gdftopt
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao
    
    vtmp_buf = cp.empty(nao*nao)
    vmat = cp.zeros((nao, nao))
    p0 = p1 = 0
    buf = None
    
    for ao_mask, idx, weight, _ in gpu_ni.block_loop(
            _sorted_mol, grids, nao, ao_deriv, max_memory=None):
        p0, p1 = p1, p1 + weight.size
        nao_sub = len(idx)
        vtmp = cp.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
        if xctype == 'LDA':
            aow = _scale_ao(ao_mask, wv[0, p0:p1], out=buf)
            add_sparse(vmat, ao_mask.dot(aow.T, out=vtmp), idx)
        elif xctype == 'GGA':
            aow = _scale_ao(ao_mask, wv[:, p0:p1], out=buf)
            add_sparse(vmat, ao_mask[0].dot(aow.T, out=vtmp), idx)
            
    vmat = opt.unsort_orbitals(vmat, axis=[0, 1])
    if xctype != 'LDA':
        transpose_sum(vmat)
        
    mat = vmat
    time_xc = time.time() - t_xc_start
    
    t_diag_start = time.time()
    # 3. Diagonalize Fock matrix on GPU
    h_core_cp = cp.asarray(h_core)
    s_ovlp_cp = cp.asarray(s_ovlp)
    
    if J_anal is not None:
        H_final_cp = h_core_cp + mat + cp.asarray(J_anal)
    else:
        H_final_cp = h_core_cp + mat
        
    orbital_energies_cp, c_final_cp = eigh(H_final_cp, s_ovlp_cp)
    orbital_energies = orbital_energies_cp.get()
    mo_coefficients = c_final_cp.get() if return_mo_data else None
    homo = orbital_energies[nocc - 1]
    lumo = orbital_energies[nocc]
    gap = lumo - homo
    
    c_occ_cp = c_final_cp[:, :nocc]
    dm_cp = 2 * cp.dot(c_occ_cp, c_occ_cp.T)
    dm = dm_cp.get()
    
    # Clean GPU memory
    del mat, H_final_cp, orbital_energies_cp, c_final_cp, c_occ_cp, dm_cp
    cp.get_default_memory_pool().free_all_blocks()
    time_diag_solve = time.time() - t_diag_start
    
    extra_timings = {
        'time_j': time_j,
        'time_xc': time_xc,
        'time_diag': time_diag_solve
    }
    
    base_result = (dm, (float(homo), float(lumo), float(gap)), extra_timings)
    if return_mo_data:
        return (*base_result, orbital_energies, mo_coefficients)
    return base_result


def main():
    print(
        "This module provides shared PaiNN inference and density-matrix helpers. "
        "Use the dedicated scripts in test_scripts for evaluations."
    )


if __name__ == "__main__":
    main()