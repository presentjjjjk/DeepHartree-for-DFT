"""One-shot Fock construction and property definitions used by this project."""

from __future__ import annotations

import math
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
