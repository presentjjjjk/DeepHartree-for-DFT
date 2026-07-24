"""
PaiNN model-to-density-matrix pipeline shared by test-set evaluation scripts.

Loads a PaiNN model, runs inference to predict the electron density
on a PySCF grid, constructs the effective Hamiltonian, and diagonalizes once
(no SCF iteration) to produce a density matrix.

Reuses verified logic from evaluate_scf_speedup.py.
"""

import numpy as np
import torch

from evaluate_scf_speedup import (
    PROJECT_DIRS,
    load_core_density_parameters,
    resolve_checkpoint,
    load_selected_model,
    build_edge_index_from_coords,
    compute_painn_fields,
    compute_painn_hybrid7_fields,
    clear_painn_cuda_cache,
    density_to_dm,
)


def _generate_grid(mol, grid_level=3):
    """Generate PySCF DFT grid for a molecule."""
    from pyscf import dft

    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    return grids.coords, grids.weights


def load_model_and_params(
    model_name,
    dataset_name,
    checkpoint_path=None,
    device="cuda",
    lebedev_order=11,
):
    """Load model weights and core-density parameters for a model×dataset project.

    Returns (model, param, project_dir, checkpoint_path).
    """
    project_dir = PROJECT_DIRS[(model_name, dataset_name)]
    param = load_core_density_parameters(project_dir)
    resolved = resolve_checkpoint(project_dir, checkpoint_path)
    model = load_selected_model(
        model_name, project_dir, param, resolved, device, lebedev_order
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, param, project_dir, str(resolved)


def predict_painn_density_and_dm(
    model,
    mol,
    device="cuda",
    grid_level=3,
    chunk_size=2048,
    xc="PBE",
    derivative_method="autograd",
    fd_step=0.04,
    report_chunks=True,
    return_mo_data=False,
):
    """PaiNN inference → electron density → one-shot density matrix.

    Returns density, optional Gaussian parameters, grid data, density matrix,
    and frontier energies from the same diagonalization.  With
    ``return_mo_data=True``, the complete energy vector and AO-basis MO
    coefficient matrix are appended. PaiNN parameters are omitted because its
    multipoles use the density matrix.
    """
    atom_charges = np.array(mol.atom_charges(), dtype=np.float32)
    atom_coords = np.array(mol.atom_coords(), dtype=np.float32)

    charges_t = torch.tensor(
        atom_charges, dtype=torch.float32, device=device
    ).unsqueeze(1)
    coords_t = torch.tensor(atom_coords, dtype=torch.float32, device=device)
    edge_index = build_edge_index_from_coords(coords_t, r_cut=model.r_cut)

    grid_coords, grid_weights = _generate_grid(mol, grid_level=grid_level)

    if derivative_method not in {"autograd", "hybrid7"}:
        raise ValueError(
            "PaiNN derivative_method must be 'autograd' or 'hybrid7'"
        )
    if fd_step <= 0.0:
        raise ValueError("PaiNN finite-difference step must be positive")

    if derivative_method == "hybrid7":
        rho, grad_rho, v_h = compute_painn_hybrid7_fields(
            model,
            charges_t,
            coords_t,
            edge_index,
            grid_coords,
            device,
            chunk_size=chunk_size,
            step=fd_step,
            report_chunks=report_chunks,
        )
    else:
        rho, grad_rho, v_h = compute_painn_fields(
            model,
            charges_t,
            coords_t,
            edge_index,
            grid_coords,
            device,
            chunk_size=chunk_size,
            report_chunks=report_chunks,
        )
    clear_painn_cuda_cache(device)

    dm_result = density_to_dm(
        mol,
        grid_coords,
        grid_weights,
        v_h,
        rho,
        grad_rho,
        xc=xc,
        analytical_j=False,
        gaussian_params=None,
        return_mo_data=return_mo_data,
    )
    dm_model, frontier_energies, _ = dm_result[:3]

    result = (
        rho,
        None,
        None,
        grid_coords,
        grid_weights,
        dm_model,
        frontier_energies,
    )
    if return_mo_data:
        return (*result, dm_result[3], dm_result[4])
    return result


def predict_density_and_dm(
    model_name,
    model,
    mol,
    param,
    device="cuda",
    grid_level=3,
    chunk_size=2048,
    xc="PBE",
    painn_derivative="autograd",
    painn_fd_step=0.04,
    painn_report_chunks=True,
    return_mo_data=False,
):
    """Run PaiNN inference and construct a one-shot density matrix."""
    if model_name != "painn":
        raise ValueError("This repository publishes PaiNN models only.")
    return predict_painn_density_and_dm(
        model,
        mol,
        device=device,
        grid_level=grid_level,
        chunk_size=chunk_size,
        xc=xc,
        derivative_method=painn_derivative,
        fd_step=painn_fd_step,
        report_chunks=painn_report_chunks,
        return_mo_data=return_mo_data,
    )