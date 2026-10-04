"""GPU matrix construction used by the standalone wall-clock benchmark."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


HYBRID7_STEP_BOHR = 0.03


def track_scf_cycles(mf: Any) -> None:
    mf._wallclock_cycles = 0
    previous = getattr(mf, "callback", None)

    def callback(environment: dict[str, Any]) -> None:
        cycle = environment.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            mf._wallclock_cycles = max(mf._wallclock_cycles, int(cycle) + 1)
        else:
            mf._wallclock_cycles += 1
        if previous is not None:
            previous(environment)

    mf.callback = callback


def synchronize_gpu() -> None:
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()


def activate_cupy_device(value: str) -> None:
    import cupy as cp

    if value == "cuda":
        index = 0
    elif value.startswith("cuda:"):
        index = int(value.split(":", 1)[1])
    else:
        raise ValueError(f"GPU methods require --device cuda or cuda:N, got {value!r}")
    cp.cuda.Device(index).use()


def build_gaussian_auxmol(mol: Any, gaussian_evaluator: Any) -> tuple[Any, np.ndarray]:
    """Represent model Gaussian charges as auxiliary s shells."""
    from pyscf import gto

    atom_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    distances = np.linalg.norm(
        gaussian_evaluator.centers[:, None, :] - atom_coords[None, :, :], axis=2
    )
    shell_atoms = np.argmin(distances, axis=1)
    if np.max(np.min(distances, axis=1), initial=0.0) > 1.0e-8:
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
            alpha = float(gaussian_evaluator.sigmas[shell_index] ** -2)
            charge = float(gaussian_evaluator.charges[shell_index])
            shells.append([0, [alpha, 1.0]])
            coefficients.append(charge * (alpha / (2.0 * math.pi)) ** 0.75)
            expected_exponents.append(alpha)
        basis[label] = shells

    auxmol = gto.M(atom=atoms, basis=basis, unit="Bohr", charge=0, spin=0, verbose=0)
    actual_exponents = np.asarray([auxmol.bas_exp(index)[0] for index in range(auxmol.nbas)])
    if auxmol.nao != len(coefficients) or not np.array_equal(
        actual_exponents, np.asarray(expected_exponents)
    ):
        raise RuntimeError("Auxiliary Gaussian shell ordering changed")
    return auxmol, np.asarray(coefficients, dtype=np.float64)


def build_analytic_global_j(mol: Any, gaussian_evaluator: Any) -> tuple[np.ndarray, float]:
    """Contract GPU three-center integrals with the model Gaussian density."""
    import cupy as cp
    from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec

    started = time.perf_counter()
    auxmol, coefficients = build_gaussian_auxmol(mol, gaussian_evaluator)
    matrix_gpu = contract_int3c2e_auxvec(mol, auxmol, cp.asarray(coefficients))
    synchronize_gpu()
    return cp.asnumpy(matrix_gpu), time.perf_counter() - started


def integrate_effective_matrix_blocks(
    mol: Any,
    grid_coords: Any,
    grid_weights: Any,
    xc: str,
    field_provider: Any,
    subtract_provider: Any | None = None,
) -> np.ndarray:
    """Integrate streamed GGA potential fields over GPU4PySCF AO blocks."""
    import cupy as cp
    from gpu4pyscf.dft import Grids
    from gpu4pyscf.dft.numint import NumInt, _scale_ao, add_sparse
    from gpu4pyscf.lib.cupy_helper import transpose_sum

    grids = Grids(mol)
    grids.coords = cp.asarray(grid_coords)
    grids.weights = cp.asarray(grid_weights)
    numerical_integration = NumInt().build(mol, grids)
    xctype = numerical_integration._xc_type(xc).upper()
    if xctype != "GGA":
        raise ValueError(f"Only GGA functionals are supported, got {xc!r}")

    optimizer = numerical_integration.gdftopt
    sorted_molecule = optimizer._sorted_mol
    sorted_nao = sorted_molecule.nao
    temporary_buffer = cp.empty(sorted_nao * sorted_nao, dtype=cp.float64)
    potential_matrix = cp.zeros((sorted_nao, sorted_nao), dtype=cp.float64)
    ao_buffer = None
    start = stop = 0

    def effective(fields: tuple[Any, Any, Any]) -> Any:
        density, density_gradient, hartree_potential = fields
        rho_gpu = cp.empty((4, len(density)), dtype=cp.float64)
        rho_gpu[0] = cp.asarray(density)
        rho_gpu[1:4] = cp.asarray(density_gradient).T
        _, values = numerical_integration.eval_xc_eff(
            xc, rho_gpu, deriv=1, xctype=xctype
        )[:2]
        values = cp.asarray(values, order="C")
        values[0] += cp.asarray(hartree_potential)
        return values

    for ao_mask, indices, weights, coords in numerical_integration.block_loop(
        sorted_molecule, grids, sorted_nao, 1,
        max_memory=None, strict_grid_order=True,
    ):
        start, stop = stop, stop + ao_mask.shape[-1]
        block_fields = field_provider(start, stop, coords)
        subtract_fields = (
            subtract_provider(start, stop, coords)
            if subtract_provider is not None else None
        )
        if len(indices) == 0:
            continue

        effective_potential = effective(block_fields)
        if subtract_fields is not None:
            effective_potential -= effective(subtract_fields)
        weighted_potential = effective_potential * weights
        weighted_potential[0] *= 0.5
        subset_nao = len(indices)
        temporary = cp.ndarray((subset_nao, subset_nao), memptr=temporary_buffer.data)
        weighted_ao = _scale_ao(ao_mask, weighted_potential, out=ao_buffer)
        add_sparse(
            potential_matrix,
            ao_mask[0].dot(weighted_ao.T, out=temporary),
            indices,
        )
        del effective_potential, weighted_potential, weighted_ao

    potential_matrix = optimizer.unsort_orbitals(potential_matrix, axis=[0, 1])
    transpose_sum(potential_matrix)
    synchronize_gpu()
    return cp.asnumpy(potential_matrix)
