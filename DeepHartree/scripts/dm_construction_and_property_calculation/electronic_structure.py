"""One-shot Fock construction and property definitions used by this project."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


HARTREE_TO_EV = 27.211386245988
AU_DIPOLE_TO_DEBYE = 2.541746473


def build_one_shot_density_matrix(
    mol: Any,
    grid_coords: np.ndarray,
    grid_weights: np.ndarray,
    density: np.ndarray,
    density_gradient: np.ndarray,
    hartree_potential: np.ndarray,
    xc: str,
    ao_chunk_size: int,
) -> dict[str, Any]:
    """Build F[rho_model], diagonalize it once, and return D^(0).

    XC matrix integration and the Harris terms use precisely the same supplied
    model density and gradient on the level-3 grid.
    """
    from pyscf import dft, scf
    from pyscf.dft import numint

    ni = dft.numint.NumInt()
    xctype = ni._xc_type(xc).upper()
    if xctype != "GGA":
        raise ValueError(
            f"This evaluator currently supports GGA functionals; {xc!r} "
            f"has PySCF type {xctype!r}"
        )
    nao = mol.nao_nr()
    v_h_matrix = np.zeros((nao, nao), dtype=np.float64)
    v_xc_matrix = np.zeros((nao, nao), dtype=np.float64)
    e_xc_model = 0.0
    rho_v_h = 0.0
    rho_v_xc = 0.0

    for start in range(0, len(grid_coords), ao_chunk_size):
        stop = min(start + ao_chunk_size, len(grid_coords))
        coords = grid_coords[start:stop]
        weights = grid_weights[start:stop]
        rho4 = np.vstack(
            (density[start:stop], density_gradient[start:stop].T)
        )
        ao = ni.eval_ao(mol, coords, deriv=1)
        exc, vxc = ni.eval_xc(xc, rho4, spin=0, deriv=1)[:2]
        v_xc_matrix += numint.eval_mat(
            mol, ao, weights, rho4, vxc, xctype=xctype
        )
        v_h_matrix += numint.eval_mat(
            mol,
            ao[0],
            weights,
            rho4[0],
            hartree_potential[start:stop],
            xctype="LDA",
        )

        # eval_xc_eff returns derivatives with respect to (rho, grad rho).
        # Their dot product with the same four density components is the
        # integration-by-parts form of integral rho * delta Exc/delta rho.
        exc_eff, vxc_eff = ni.eval_xc_eff(
            xc, rho4, deriv=1, xctype=xctype
        )[:2]
        e_xc_model += float(np.dot(weights, rho4[0] * exc_eff))
        rho_v_xc += float(np.dot(weights, np.sum(rho4 * vxc_eff, axis=0)))
        rho_v_h += float(
            np.dot(weights, rho4[0] * hartree_potential[start:stop])
        )

    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    fock = hcore + v_h_matrix + v_xc_matrix
    orbital_energies, mo_coefficients = scf.hf.eig(fock, overlap)
    orbital_energies = np.asarray(orbital_energies, dtype=np.float64).real
    mo_coefficients = np.asarray(mo_coefficients, dtype=np.float64).real
    nocc = mol.nelectron // 2
    occupied = mo_coefficients[:, :nocc]
    density_matrix = 2.0 * occupied @ occupied.T
    density_matrix = 0.5 * (density_matrix + density_matrix.T)

    harris_energy = (
        2.0 * float(orbital_energies[:nocc].sum())
        - 0.5 * rho_v_h
        - rho_v_xc
        + e_xc_model
        + float(mol.energy_nuc())
    )
    return {
        "density_matrix": density_matrix,
        "orbital_energies": orbital_energies,
        "mo_coefficients": mo_coefficients,
        "harris_energy": harris_energy,
        "model_density_e_xc": e_xc_model,
        "model_density_rho_v_h": rho_v_h,
        "model_density_rho_v_xc": rho_v_xc,
        "fock_matrix": fock,
    }


def _build_gaussian_auxmol(
    mol: Any,
    gaussian_parameters: tuple[Any, ...],
) -> tuple[Any, np.ndarray]:
    """Represent the model Gaussian density as normalized auxiliary s shells."""
    from pyscf import gto

    charges_tensor, sigmas_tensor, centers_tensor = gaussian_parameters
    charges = charges_tensor.detach().cpu().numpy().astype(np.float64)
    sigmas = sigmas_tensor.detach().cpu().numpy().astype(np.float64)
    centers = centers_tensor.detach().cpu().numpy().astype(np.float64)
    atom_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    distances = np.linalg.norm(
        centers[:, None, :] - atom_coords[None, :, :], axis=2
    )
    shell_atoms = np.argmin(distances, axis=1)
    if np.max(np.min(distances, axis=1), initial=0.0) > 1.0e-4:
        raise ValueError("A model Gaussian is not centered on a molecule atom")

    atoms: list[tuple[str, tuple[float, float, float]]] = []
    basis: dict[str, list[list[Any]]] = {}
    coefficients: list[float] = []
    expected_exponents: list[float] = []
    for atom_index, coordinate in enumerate(atom_coords):
        label = f"ghost:H{atom_index}"
        atoms.append((label, tuple(coordinate)))
        shells: list[list[Any]] = []
        for shell_index in np.flatnonzero(shell_atoms == atom_index):
            alpha = float(sigmas[shell_index] ** -2)
            charge = float(charges[shell_index])
            shells.append([0, [alpha, 1.0]])
            coefficients.append(charge * (alpha / (2.0 * math.pi)) ** 0.75)
            expected_exponents.append(alpha)
        basis[label] = shells

    auxmol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=0,
        spin=0,
        verbose=0,
    )
    actual_exponents = np.asarray(
        [auxmol.bas_exp(index)[0] for index in range(auxmol.nbas)]
    )
    if auxmol.nao != len(coefficients) or not np.array_equal(
        actual_exponents, np.asarray(expected_exponents)
    ):
        raise RuntimeError("Auxiliary Gaussian shell ordering changed")
    return auxmol, np.asarray(coefficients, dtype=np.float64)


def build_analytic_global_j(
    mol: Any,
    gaussian_parameters: tuple[Any, ...],
) -> tuple[np.ndarray, float]:
    """Contract GPU4PySCF three-centre integrals with the global density."""
    import cupy as cp
    from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec

    started = time.perf_counter()
    auxmol, coefficients = _build_gaussian_auxmol(mol, gaussian_parameters)
    matrix_gpu = contract_int3c2e_auxvec(
        mol, auxmol, cp.asarray(coefficients)
    )
    cp.cuda.get_current_stream().synchronize()
    return cp.asnumpy(matrix_gpu), time.perf_counter() - started


def _xc_matrix_and_terms(
    ni: Any,
    mol: Any,
    ao: np.ndarray,
    weights: np.ndarray,
    rho4: np.ndarray,
    xc: str,
    xctype: str,
) -> tuple[np.ndarray, float, float]:
    """Return Vxc, Exc and integral rho*dExc/drho for one grid block."""
    from pyscf.dft import numint

    exc, vxc = ni.eval_xc(xc, rho4, spin=0, deriv=1)[:2]
    matrix = numint.eval_mat(mol, ao, weights, rho4, vxc, xctype=xctype)
    exc_eff, vxc_eff = ni.eval_xc_eff(
        xc, rho4, deriv=1, xctype=xctype
    )[:2]
    e_xc = float(np.dot(weights, rho4[0] * exc_eff))
    rho_v_xc = float(np.dot(weights, np.sum(rho4 * vxc_eff, axis=0)))
    return matrix, e_xc, rho_v_xc


def build_hybrid_density_matrix(
    mol: Any,
    coarse_grid_coords: np.ndarray,
    coarse_grid_weights: np.ndarray,
    fine_grid_coords: np.ndarray,
    fine_grid_weights: np.ndarray,
    fields: dict[str, np.ndarray],
    gaussian_parameters: tuple[Any, ...],
    xc: str,
    ao_chunk_size: int,
) -> dict[str, Any]:
    """Build the multilevel hybrid Fock matrix and diagonalize it once.

    V_eff = J_G^analytic + J_l^0 + V_xc^3[rho_G]
            + V_xc^0[rho_G + rho_l] - V_xc^0[rho_G].
    """
    from pyscf import dft, scf
    from pyscf.dft import numint

    ni = dft.numint.NumInt()
    xctype = ni._xc_type(xc).upper()
    if xctype != "GGA":
        raise ValueError(f"Only GGA functionals are supported, got {xc!r}")
    nao = mol.nao_nr()
    coarse_matrix = np.zeros((nao, nao), dtype=np.float64)
    fine_matrix = np.zeros((nao, nao), dtype=np.float64)
    coarse_e_xc = 0.0
    coarse_rho_v_xc = 0.0
    rho_v_h = 0.0

    for start in range(0, len(coarse_grid_coords), ao_chunk_size):
        stop = min(start + ao_chunk_size, len(coarse_grid_coords))
        coords = coarse_grid_coords[start:stop]
        weights = coarse_grid_weights[start:stop]
        ao = ni.eval_ao(mol, coords, deriv=1)
        total_rho4 = np.vstack(
            (
                fields["coarse_total_density"][start:stop],
                fields["coarse_total_gradient"][start:stop].T,
            )
        )
        global_rho4 = np.vstack(
            (
                fields["coarse_global_density"][start:stop],
                fields["coarse_global_gradient"][start:stop].T,
            )
        )
        total_xc, total_exc, total_rho_v = _xc_matrix_and_terms(
            ni, mol, ao, weights, total_rho4, xc, xctype
        )
        global_xc, global_exc, global_rho_v = _xc_matrix_and_terms(
            ni, mol, ao, weights, global_rho4, xc, xctype
        )
        local_hartree = numint.eval_mat(
            mol,
            ao[0],
            weights,
            total_rho4[0],
            fields["coarse_local_potential"][start:stop],
            xctype="LDA",
        )
        coarse_matrix += local_hartree + total_xc - global_xc
        coarse_e_xc += total_exc - global_exc
        coarse_rho_v_xc += total_rho_v - global_rho_v
        total_hartree = (
            fields["coarse_local_potential"][start:stop]
            + fields["coarse_global_potential"][start:stop]
        )
        rho_v_h += float(np.dot(weights, total_rho4[0] * total_hartree))

    fine_e_xc = 0.0
    fine_rho_v_xc = 0.0
    for start in range(0, len(fine_grid_coords), ao_chunk_size):
        stop = min(start + ao_chunk_size, len(fine_grid_coords))
        weights = fine_grid_weights[start:stop]
        ao = ni.eval_ao(mol, fine_grid_coords[start:stop], deriv=1)
        global_rho4 = np.vstack(
            (
                fields["fine_global_density"][start:stop],
                fields["fine_global_gradient"][start:stop].T,
            )
        )
        matrix, e_xc, rho_v_xc = _xc_matrix_and_terms(
            ni, mol, ao, weights, global_rho4, xc, xctype
        )
        fine_matrix += matrix
        fine_e_xc += e_xc
        fine_rho_v_xc += rho_v_xc

    analytic_global_j, analytic_j_seconds = build_analytic_global_j(
        mol, gaussian_parameters
    )
    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    potential_matrix = analytic_global_j + coarse_matrix + fine_matrix
    fock = hcore + potential_matrix
    orbital_energies, mo_coefficients = scf.hf.eig(fock, overlap)
    orbital_energies = np.asarray(orbital_energies, dtype=np.float64).real
    mo_coefficients = np.asarray(mo_coefficients, dtype=np.float64).real
    nocc = mol.nelectron // 2
    occupied = mo_coefficients[:, :nocc]
    density_matrix = 2.0 * occupied @ occupied.T
    density_matrix = 0.5 * (density_matrix + density_matrix.T)

    e_xc_model = coarse_e_xc + fine_e_xc
    rho_v_xc = coarse_rho_v_xc + fine_rho_v_xc
    harris_energy = (
        2.0 * float(orbital_energies[:nocc].sum())
        - 0.5 * rho_v_h
        - rho_v_xc
        + e_xc_model
        + float(mol.energy_nuc())
    )
    return {
        "density_matrix": density_matrix,
        "orbital_energies": orbital_energies,
        "mo_coefficients": mo_coefficients,
        "harris_energy": harris_energy,
        "model_density_e_xc": e_xc_model,
        "model_density_rho_v_h": rho_v_h,
        "model_density_rho_v_xc": rho_v_xc,
        "fock_matrix": fock,
        "analytic_global_j_seconds": analytic_j_seconds,
    }


def density_matrix_properties(
    mol: Any,
    density_matrix: np.ndarray,
    xc: str,
    grid_level: int,
    orbital_energies: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute DFT energy components from one AO density matrix."""
    from pyscf import dft, scf

    dm = np.asarray(density_matrix, dtype=np.float64)
    dm = 0.5 * (dm + dm.T)
    mf = dft.RKS(mol).density_fit()
    mf.xc = xc
    mf.grids.level = grid_level
    mf.grids.build()
    hcore = np.asarray(mf.get_hcore(), dtype=np.float64)
    kinetic_matrix = np.asarray(mol.intor_symmetric("int1e_kin"), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    coulomb_matrix = np.asarray(mf.get_j(dm=dm), dtype=np.float64)
    _, e_xc, v_xc_matrix = mf._numint.nr_rks(
        mol, mf.grids, xc, dm, hermi=1
    )
    v_xc_matrix = np.asarray(v_xc_matrix, dtype=np.float64)

    e_kin = float(np.einsum("ij,ji->", dm, kinetic_matrix).real)
    e_ne = float(np.einsum("ij,ji->", dm, hcore - kinetic_matrix).real)
    e_j = 0.5 * float(np.einsum("ij,ji->", dm, coulomb_matrix).real)
    e_xc = float(np.asarray(e_xc).real)
    e_nn = float(mol.energy_nuc())
    total_energy = e_nn + e_kin + e_ne + e_j + e_xc

    if orbital_energies is None:
        fock = hcore + coulomb_matrix + v_xc_matrix
        orbital_energies, _ = scf.hf.eig(fock, overlap)
    orbital_energies = np.asarray(orbital_energies, dtype=np.float64).real
    nocc = mol.nelectron // 2
    homo = float(orbital_energies[nocc - 1])
    lumo = float(orbital_energies[nocc])

    electron_count = float(np.einsum("ij,ji->", dm, overlap).real)
    return {
        "total_energy": total_energy,
        "E_kin": e_kin,
        "E_ne": e_ne,
        "E_J": e_j,
        "E_xc": e_xc,
        "E_nn": e_nn,
        "homo": homo,
        "lumo": lumo,
        "gap": lumo - homo,
        "electron_count": electron_count,
        "dm_symmetry_error": float(np.max(np.abs(dm - dm.T))),
    }


def dipole_from_density_matrix(mol: Any, density_matrix: np.ndarray) -> np.ndarray:
    charges = np.asarray(mol.atom_charges(), dtype=np.float64)
    coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    with mol.with_common_orig(np.zeros(3)):
        position_integrals = np.asarray(
            mol.intor_symmetric("int1e_r", comp=3), dtype=np.float64
        )
    return (
        np.einsum("i,ix->x", charges, coords)
        - np.einsum("xij,ji->x", position_integrals, density_matrix)
    ).real


def dipole_from_partial_charges(
    mol: Any, atom_electron_charges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    nuclear_charges = np.asarray(mol.atom_charges(), dtype=np.float64)
    coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    partial_charges = nuclear_charges - np.asarray(
        atom_electron_charges, dtype=np.float64
    )
    dipole = np.einsum("i,ix->x", partial_charges, coords)
    return partial_charges, dipole


def occupied_subspace_overlap(
    mol: Any, model_dm: np.ndarray, reference_dm: np.ndarray
) -> float:
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    numerator = np.einsum(
        "ij,jk,kl,li->",
        model_dm, overlap, reference_dm, overlap,
        optimize=True,
    )
    return float(numerator.real / (2.0 * mol.nelectron))


def fixed_point_density_error(
    mol: Any,
    grid_coords: np.ndarray,
    grid_weights: np.ndarray,
    model_density: np.ndarray,
    one_shot_dm: np.ndarray,
    ao_chunk_size: int,
) -> float:
    """delta_FP = integral |rho_model-rho[D0]| / N_e."""
    from pyscf import dft

    total = 0.0
    for start in range(0, len(grid_coords), ao_chunk_size):
        stop = min(start + ao_chunk_size, len(grid_coords))
        ao = dft.numint.eval_ao(mol, grid_coords[start:stop])
        fixed_point_density = dft.numint.eval_rho(
            mol, ao, one_shot_dm, hermi=1
        )
        total += float(
            np.dot(
                grid_weights[start:stop],
                np.abs(model_density[start:stop] - fixed_point_density),
            )
        )
    return total / float(mol.nelectron)


def scalar_errors(prediction: float, reference: float) -> dict[str, float]:
    signed = float(prediction - reference)
    return {"signed_error": signed, "absolute_error": abs(signed)}


def ensure_finite_mapping(mapping: dict[str, Any], context: str) -> None:
    def visit(value: Any) -> bool:
        if isinstance(value, dict):
            return all(visit(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(visit(item) for item in value)
        if value is None or isinstance(value, (str, bool, int)):
            return True
        return math.isfinite(float(value))

    if not visit(mapping):
        raise FloatingPointError(f"Non-finite value in {context}")
