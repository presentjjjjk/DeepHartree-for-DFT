"""One-shot Fock construction used by the KS-spectrum analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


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
