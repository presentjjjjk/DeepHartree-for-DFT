#!/usr/bin/env python3
"""Compare coarse-XC and fine-global-XC one-shot DeepHartree schemes.

Every reported energy is reevaluated from the method's post-diagonalization
density matrix with one common GPU4PySCF-DF/PBE/level-3 evaluator.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmark_common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_FIXED_PARAMETERS,
    HYBRID7_STEP_BOHR,
    activate_cupy_device,
    build_analytic_global_j,
    make_gpu_grid,
    system_atoms,
    to_numpy,
)
from model_fields import FieldEvaluator, load_fixed_parameters, load_model


MOLECULES = (
    ("methane", "alkane", 1),
    ("ethane", "alkane", 2),
    ("ethylene_glycol", "peg", 1),
)
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL_MOL = 627.5094740631
GLOBAL_BLOCK = 10_000
FINE_LEVELS = (3, 4, 5)


def synchronize() -> None:
    import cupy as cp

    torch.cuda.synchronize()
    cp.cuda.get_current_stream().synchronize()


def release_gpu_caches() -> None:
    import cupy as cp

    synchronize()
    torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def global_xc_fields(
    evaluator: FieldEvaluator, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    density = np.empty(len(coords), dtype=np.float64)
    gradient = np.empty((len(coords), 3), dtype=np.float64)
    for start in range(0, len(coords), GLOBAL_BLOCK):
        stop = min(start + GLOBAL_BLOCK, len(coords))
        density[start:stop], gradient[start:stop] = (
            evaluator.gaussian_evaluator.evaluate_density_gradient(
                coords[start:stop]
            )
        )
    return density, gradient, np.zeros(len(coords), dtype=np.float64)


def integrate_effective_matrix(
    mol: Any,
    coords: np.ndarray,
    weights: np.ndarray,
    fields: tuple[np.ndarray, np.ndarray, np.ndarray],
    xc: str,
    subtract_fields: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Integrate J+Vxc, optionally subtracting Vxc of a second density."""
    import cupy as cp
    from gpu4pyscf.dft import Grids
    from gpu4pyscf.dft.numint import NumInt, _scale_ao, add_sparse
    from gpu4pyscf.lib.cupy_helper import transpose_sum

    grids = Grids(mol)
    grids.coords = cp.asarray(coords)
    grids.weights = cp.asarray(weights)
    ni = NumInt().build(mol, grids)
    if ni._xc_type(xc).upper() != "GGA":
        raise ValueError("This experiment requires a GGA functional")

    def effective(values: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Any:
        density, gradient, hartree = values
        rho = cp.empty((4, len(coords)), dtype=cp.float64)
        rho[0] = cp.asarray(density)
        rho[1:4] = cp.asarray(gradient).T
        veff = cp.asarray(
            ni.eval_xc_eff(xc, rho, deriv=1, xctype="GGA")[1], order="C"
        )
        veff[0] += cp.asarray(hartree)
        return veff

    values = effective(fields)
    if subtract_fields is not None:
        values -= effective(subtract_fields)

    optimizer = ni.gdftopt
    sorted_mol = optimizer._sorted_mol
    sorted_nao = sorted_mol.nao
    temporary_buffer = cp.empty(sorted_nao * sorted_nao, dtype=cp.float64)
    matrix = cp.zeros((sorted_nao, sorted_nao), dtype=cp.float64)
    start = stop = 0
    for ao, indices, block_weights, _ in ni.block_loop(
        sorted_mol,
        grids,
        sorted_nao,
        1,
        max_memory=None,
        strict_grid_order=True,
    ):
        start, stop = stop, stop + ao.shape[-1]
        if len(indices) == 0:
            continue
        weighted = values[:, start:stop] * block_weights
        weighted[0] *= 0.5
        subset_nao = len(indices)
        temporary = cp.ndarray(
            (subset_nao, subset_nao), memptr=temporary_buffer.data
        )
        weighted_ao = _scale_ao(ao, weighted)
        add_sparse(matrix, ao[0].dot(weighted_ao.T, out=temporary), indices)
    matrix = optimizer.unsort_orbitals(matrix, axis=[0, 1])
    transpose_sum(matrix)
    synchronize()
    return cp.asnumpy(matrix)


def solve_one_shot(mol: Any, potential: np.ndarray) -> dict[str, Any]:
    import cupy as cp
    from pyscf import scf
    from gpu4pyscf.lib.cupy_helper import eigh

    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    energies_gpu, coefficients_gpu = eigh(
        cp.asarray(hcore + potential), cp.asarray(overlap)
    )
    nocc = mol.nelectron // 2
    occupied = coefficients_gpu[:, :nocc]
    dm_gpu = 2.0 * occupied.dot(occupied.T)
    energies = cp.asnumpy(energies_gpu)
    dm = cp.asnumpy(dm_gpu)
    synchronize()
    return {
        "density_matrix": 0.5 * (dm + dm.T),
        "homo": float(energies[nocc - 1]),
        "lumo": float(energies[nocc]),
        "gap": float(energies[nocc] - energies[nocc - 1]),
    }


def components_from_dm(mf: Any, mol: Any, dm: np.ndarray) -> dict[str, float]:
    import cupy as cp

    veff = mf.get_veff(mol, cp.asarray(dm))
    synchronize()
    kinetic_matrix = np.asarray(mol.intor_symmetric("int1e_kin"))
    nuclear_matrix = np.asarray(mol.intor_symmetric("int1e_nuc"))
    kinetic = float(np.einsum("ij,ji->", dm, kinetic_matrix).real)
    electron_nuclear = float(np.einsum("ij,ji->", dm, nuclear_matrix).real)
    hartree = float(to_numpy(veff.ecoul))
    exc = float(to_numpy(veff.exc))
    enuc = float(mol.energy_nuc())
    return {
        "kinetic_hartree": kinetic,
        "electron_nuclear_hartree": electron_nuclear,
        "one_electron_hartree": kinetic + electron_nuclear,
        "hartree_energy_hartree": hartree,
        "xc_energy_hartree": exc,
        "nuclear_repulsion_hartree": enuc,
        "consistent_total_energy_hartree": (
            kinetic + electron_nuclear + hartree + exc + enuc
        ),
    }


def reference_and_components(
    mol: Any, methods: dict[str, dict[str, Any]], xc: str
) -> dict[str, Any]:
    from gpu4pyscf.dft import rks as gpu_rks

    truth_mf = gpu_rks.RKS(mol, xc=xc).density_fit()
    truth_mf.grids.level = 3
    truth_mf.conv_tol = 1.0e-9
    truth_mf.max_cycle = 100
    started = time.perf_counter()
    truth_energy = truth_mf.kernel()
    synchronize()
    truth_seconds = time.perf_counter() - started
    truth_dm = to_numpy(truth_mf.make_rdm1()).astype(np.float64)
    truth_orbitals = to_numpy(truth_mf.mo_energy).astype(np.float64)
    nocc = mol.nelectron // 2

    evaluator = gpu_rks.RKS(mol, xc=xc).density_fit()
    evaluator.grids.level = 3
    truth_components = components_from_dm(evaluator, mol, truth_dm)
    for result in methods.values():
        result["energy_components"] = components_from_dm(
            evaluator, mol, result["density_matrix"]
        )

    full_result = methods["full_numerical_level3"]
    full_dm = full_result["density_matrix"]
    full_components = full_result["energy_components"]
    for result in methods.values():
        delta_dm = result["density_matrix"] - truth_dm
        component_errors: dict[str, float] = {}
        for key, truth_value in truth_components.items():
            stem = key.removesuffix("_hartree")
            delta = result["energy_components"][key] - truth_value
            component_errors[f"{stem}_error_hartree"] = delta
            component_errors[f"{stem}_error_kcal_mol"] = (
                delta * HARTREE_TO_KCAL_MOL
            )
        result["errors_vs_gpu4pyscf_df"] = {
            "energy_component_errors": component_errors,
            "dm_frobenius_error": float(np.linalg.norm(delta_dm)),
            "dm_relative_frobenius_error": float(
                np.linalg.norm(delta_dm) / np.linalg.norm(truth_dm)
            ),
            "homo_error_ev": (result["homo"] - truth_orbitals[nocc - 1])
            * HARTREE_TO_EV,
            "lumo_error_ev": (result["lumo"] - truth_orbitals[nocc])
            * HARTREE_TO_EV,
            "gap_error_ev": (
                result["gap"]
                - (truth_orbitals[nocc] - truth_orbitals[nocc - 1])
            )
            * HARTREE_TO_EV,
        }

        delta_full_dm = result["density_matrix"] - full_dm
        versus_full_components: dict[str, float] = {}
        for key, full_value in full_components.items():
            stem = key.removesuffix("_hartree")
            delta = result["energy_components"][key] - full_value
            versus_full_components[f"{stem}_error_hartree"] = delta
            versus_full_components[f"{stem}_error_kcal_mol"] = (
                delta * HARTREE_TO_KCAL_MOL
            )
        result["errors_vs_full_numerical_level3"] = {
            "energy_component_errors": versus_full_components,
            "dm_frobenius_error": float(np.linalg.norm(delta_full_dm)),
            "dm_relative_frobenius_error": float(
                np.linalg.norm(delta_full_dm) / np.linalg.norm(full_dm)
            ),
        }
        result.pop("density_matrix")

    return {
        "converged": bool(truth_mf.converged),
        "wall_seconds": truth_seconds,
        "scf_total_energy_hartree": float(to_numpy(truth_energy)),
        "energy_components": truth_components,
        "common_evaluator_minus_scf_total_hartree": (
            truth_components["consistent_total_energy_hartree"]
            - float(to_numpy(truth_energy))
        ),
    }


def package(solved: dict[str, Any], seconds: float, ngrid: int) -> dict[str, Any]:
    return {**solved, "wall_seconds": seconds, "n_grid_points": ngrid}


def run_molecule(
    name: str, system: str, monomers: int, model: Any, device: torch.device
) -> dict[str, Any]:
    from pyscf import gto

    basis, xc, chunk_size = "def2-svp", "PBE", 10_000
    mol = gto.M(
        atom=system_atoms(system, monomers),
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    started = time.perf_counter()
    evaluator = FieldEvaluator(
        model, mol, "hybrid7", device, HYBRID7_STEP_BOHR, 1.0e-9
    )
    synchronize()
    encoding_seconds = time.perf_counter() - started

    warm_coords, _ = make_gpu_grid(mol, 0)
    evaluator.evaluate_local(warm_coords[:128], 128)
    release_gpu_caches()

    global_j, analytic_j_seconds = build_analytic_global_j(
        mol, evaluator.gaussian_evaluator
    )
    n_gaussian_shells = len(evaluator.gaussian_evaluator.charges)
    release_gpu_caches()

    def build_fine_global_xc(level: int) -> tuple[np.ndarray, int, float]:
        fine_started = time.perf_counter()
        coords, weights = make_gpu_grid(mol, level)
        fields = global_xc_fields(evaluator, coords)
        matrix = integrate_effective_matrix(mol, coords, weights, fields, xc)
        elapsed = time.perf_counter() - fine_started
        count = len(coords)
        del coords, weights, fields
        gc.collect()
        release_gpu_caches()
        return matrix, count, elapsed

    # Untimed AO/XC warm-up, followed by the measured fine-global contribution.
    warm_global_xc, _, _ = build_fine_global_xc(3)
    del warm_global_xc
    fine_global_xc: dict[int, np.ndarray] = {}
    fine_ngrid: dict[int, int] = {}
    fine_global_seconds: dict[int, float] = {}
    for fine_level in FINE_LEVELS:
        (
            fine_global_xc[fine_level],
            fine_ngrid[fine_level],
            fine_global_seconds[fine_level],
        ) = build_fine_global_xc(fine_level)

    methods: dict[str, dict[str, Any]] = {}
    for level in (0, 1):
        fields_started = time.perf_counter()
        coords, weights = make_gpu_grid(mol, level)
        local_density, local_gradient, local_hartree = evaluator.evaluate_local(
            coords, chunk_size
        )
        global_density, global_gradient, zero_hartree = global_xc_fields(
            evaluator, coords
        )
        total_fields = (
            local_density + global_density,
            local_gradient + global_gradient,
            local_hartree,
        )
        global_fields = (global_density, global_gradient, zero_hartree)
        fields_seconds = time.perf_counter() - fields_started

        old_started = time.perf_counter()
        old_coarse = integrate_effective_matrix(
            mol, coords, weights, total_fields, xc
        )
        old_solved = solve_one_shot(mol, global_j + old_coarse)
        old_seconds = (
            encoding_seconds
            + analytic_j_seconds
            + fields_seconds
            + time.perf_counter() - old_started
        )
        methods[f"old_coarse_total_xc_level{level}"] = package(
            old_solved, old_seconds, len(coords)
        )
        release_gpu_caches()

        correction_started = time.perf_counter()
        coarse_correction = integrate_effective_matrix(
            mol,
            coords,
            weights,
            total_fields,
            xc,
            subtract_fields=global_fields,
        )
        correction_seconds = time.perf_counter() - correction_started
        for fine_level in FINE_LEVELS:
            solve_started = time.perf_counter()
            new_solved = solve_one_shot(
                mol,
                global_j + fine_global_xc[fine_level] + coarse_correction,
            )
            solve_seconds = time.perf_counter() - solve_started
            new_seconds = (
                encoding_seconds
                + analytic_j_seconds
                + fine_global_seconds[fine_level]
                + fields_seconds
                + correction_seconds
                + solve_seconds
            )
            method_name = (
                f"new_global_xc_fine{fine_level}_coarse{level}"
            )
            methods[method_name] = package(
                new_solved, new_seconds, len(coords)
            )
            methods[method_name]["fine_grid_points"] = fine_ngrid[fine_level]
            del new_solved
        del (
            coords,
            weights,
            local_density,
            local_gradient,
            local_hartree,
            global_density,
            global_gradient,
            zero_hartree,
            total_fields,
            global_fields,
            old_coarse,
            old_solved,
            coarse_correction,
        )
        gc.collect()
        release_gpu_caches()

    full_started = time.perf_counter()
    coords, weights = make_gpu_grid(mol, 3)
    full_fields = evaluator.evaluate(coords, chunk_size)
    full_matrix = integrate_effective_matrix(
        mol, coords, weights, full_fields, xc
    )
    full_solved = solve_one_shot(mol, full_matrix)
    full_seconds = encoding_seconds + time.perf_counter() - full_started
    methods["full_numerical_level3"] = package(
        full_solved, full_seconds, len(coords)
    )
    del coords, weights, full_fields, full_matrix, full_solved, evaluator
    gc.collect()
    release_gpu_caches()

    truth = reference_and_components(mol, methods, xc)
    release_gpu_caches()
    return {
        "molecule": name,
        "natm": mol.natm,
        "nao": mol.nao_nr(),
        "n_gaussian_shells": n_gaussian_shells,
        "encoding_seconds": encoding_seconds,
        "analytic_global_j_seconds": analytic_j_seconds,
        "fine_global_xc_seconds": fine_global_seconds,
        "fine_grid_points": fine_ngrid,
        "gpu4pyscf_df_truth": truth,
        "methods": methods,
    }


def main() -> None:
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(0.80, device)
    activate_cupy_device(str(device))
    model = load_model(
        DEFAULT_CHECKPOINT,
        load_fixed_parameters(DEFAULT_FIXED_PARAMETERS),
        device,
    )

    molecules = []
    for name, system, monomers in MOLECULES:
        print(f"Testing {name}...", flush=True)
        result = run_molecule(name, system, monomers, model, device)
        molecules.append(result)
        for method, values in result["methods"].items():
            errors = values["errors_vs_gpu4pyscf_df"]
            de = errors["energy_component_errors"][
                "consistent_total_energy_error_kcal_mol"
            ]
            print(
                f"  {method}: {values['wall_seconds']:.3f}s, "
                f"dE={de:+.3f} kcal/mol, "
                f"DMrel={errors['dm_relative_frobenius_error']:.3e}",
                flush=True,
            )

    output = Path("results/multilevel_xc_fine_level_comparison.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "basis": "def2-svp",
                "xc": "PBE",
                "truth": "converged GPU4PySCF-DF level-3 RKS",
                "energy_protocol": (
                    "all components reevaluated from each post-diagonalization "
                    "density matrix with one common DF/PBE/level-3 evaluator"
                ),
                "old_formula": (
                    "J_G^analytic + J_l^c + V_xc^c[rho_G+rho_l]"
                ),
                "new_formula": (
                    "J_G^analytic + J_l^c + V_xc^f[rho_G] + "
                    "V_xc^c[rho_G+rho_l] - V_xc^c[rho_G]"
                ),
                "fine_global_xc_levels": list(FINE_LEVELS),
                "molecules": molecules,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
