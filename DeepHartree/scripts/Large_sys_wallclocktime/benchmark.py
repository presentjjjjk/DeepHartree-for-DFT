#!/usr/bin/env python3
"""Compare hybrid-initialized and MINAO-initialized PBE SCF wall times."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent

from hybrid_gpu import (
    HYBRID7_STEP_BOHR,
    activate_cupy_device,
    build_analytic_global_j,
    integrate_effective_matrix_blocks,
    synchronize_gpu,
    track_scf_cycles,
)
from model_fields import FieldEvaluator, load_fixed_parameters, load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", type=Path, help="XYZ geometry in Angstrom")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--model-scf-backend", choices=("gpu4pyscf", "cpu-pyscf"),
                        default="gpu4pyscf")
    parser.add_argument("--miniao-backend", choices=("gpu4pyscf", "cpu-pyscf"),
                        default="gpu4pyscf")
    parser.add_argument("--checkpoint", type=Path,
                        default=HERE.parents[1] / "painn_qm9_l1/training_results/best_model.pth")
    parser.add_argument("--fixed-parameter-dir", type=Path,
                        default=HERE.parents[1] / "painn_qm9_l1/core_density_fitting")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk-size", type=int, default=5000,
                        help="Coarse model grid points per inference chunk")
    parser.add_argument("--grid-level", type=int, default=3,
                        help="Fine global XC and both SCF grids (default: 3)")
    parser.add_argument("--conv-tol", type=float, default=1e-9)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, default=HERE / "results/result.json")
    parser.add_argument("--miniao-only", action="store_true",
                        help="Run only the baseline (useful for CPU validation)")
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.grid_level < 0 or args.max_cycle <= 0:
        parser.error("chunk-size and max-cycle must be positive; grid-level nonnegative")
    if args.conv_tol <= 0 or args.threads <= 0:
        parser.error("conv-tol and threads must be positive")
    if not args.xyz.is_file():
        parser.error(f"XYZ file not found: {args.xyz}")
    if not args.miniao_only:
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint not found: {args.checkpoint}")
        if not args.fixed_parameter_dir.is_dir():
            parser.error(f"Fixed parameters not found: {args.fixed_parameter_dir}")
    return args


def read_xyz(path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("XYZ needs an atom count and a comment line")
    count = int(lines[0].strip())
    rows = [line.split() for line in lines[2:] if line.strip()]
    if len(rows) != count:
        raise ValueError(f"XYZ declares {count} atoms, found {len(rows)}")
    atoms = []
    for row in rows:
        if len(row) != 4 or row[0].capitalize() not in {"H", "C", "N", "O", "F"}:
            raise ValueError(f"Invalid or unsupported XYZ atom: {row}")
        values = tuple(float(x) for x in row[1:])
        if not np.isfinite(values).all():
            raise ValueError("XYZ contains nonfinite coordinates")
        atoms.append((row[0].capitalize(), values))
    return atoms


def make_mol(atoms: list[tuple[str, tuple[float, float, float]]], basis: str) -> Any:
    from pyscf import gto

    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", charge=0,
                spin=0, verbose=0)
    if mol.nelectron % 2:
        raise ValueError("This neutral structure has an odd electron count; RKS requires closed shell")
    return mol


def make_rks(mol: Any, backend: str, args: argparse.Namespace) -> Any:
    if backend == "gpu4pyscf":
        from gpu4pyscf.dft import rks

        mf = rks.RKS(mol, xc="PBE")
    else:
        from pyscf import dft

        mf = dft.RKS(mol, xc="PBE")
    mf.grids.level = args.grid_level
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    track_scf_cycles(mf)
    return mf


def make_gpu_grid(mol: Any, level: int) -> tuple[Any, np.ndarray, np.ndarray]:
    import cupy as cp
    from gpu4pyscf.dft import Grids

    grids = Grids(mol)
    grids.level = level
    grids.build()
    synchronize_gpu()
    return grids, cp.asnumpy(grids.coords), cp.asnumpy(grids.weights)


def hybrid_initial_dm(mol: Any, model: Any, device: Any, args: argparse.Namespace,
                      coarse: tuple[np.ndarray, np.ndarray]) -> tuple[
                          Any, dict[str, float], Any, np.ndarray, np.ndarray]:
    """Jg + Jl(0) + Vxc[g](fine) + Vxc[g+l](0) - Vxc[g](0)."""
    import cupy as cp
    import torch
    from pyscf import scf
    from gpu4pyscf.lib.cupy_helper import eigh

    coarse_coords, coarse_weights = coarse
    timings: dict[str, float] = {}
    inference_start = time.perf_counter()
    evaluator = FieldEvaluator(model, mol, "hybrid7", device, HYBRID7_STEP_BOHR)
    ngrid = len(coarse_coords)
    total_density = np.empty(ngrid)
    total_gradient = np.empty((ngrid, 3))
    global_density = np.empty(ngrid)
    global_gradient = np.empty((ngrid, 3))
    local_hartree = np.empty(ngrid)
    for start in range(0, ngrid, args.chunk_size):
        stop = min(start + args.chunk_size, ngrid)
        coords = coarse_coords[start:stop]
        local = evaluator.evaluate_local(coords, args.chunk_size)
        global_rho, global_grad = evaluator.gaussian_evaluator.evaluate_density_gradient(coords)
        total_density[start:stop] = local[0] + global_rho
        total_gradient[start:stop] = local[1] + global_grad
        global_density[start:stop] = global_rho
        global_gradient[start:stop] = global_grad
        local_hartree[start:stop] = local[2]
    synchronize_gpu()
    timings["coarse_density_inference_seconds"] = time.perf_counter() - inference_start
    print(f"Hybrid coarse density: {timings['coarse_density_inference_seconds']:.2f} s", flush=True)

    matrix_start = time.perf_counter()
    torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()
    global_j, analytic_j_seconds = build_analytic_global_j(
        mol, evaluator.gaussian_evaluator)
    timings["analytic_global_j_seconds"] = analytic_j_seconds
    print(f"Hybrid analytic J: {analytic_j_seconds:.2f} s", flush=True)
    zero = np.zeros(ngrid)

    def total_provider(start: int, stop: int, _coords: Any) -> tuple[Any, Any, Any]:
        return total_density[start:stop], total_gradient[start:stop], local_hartree[start:stop]

    def global_provider(start: int, stop: int, _coords: Any) -> tuple[Any, Any, Any]:
        return global_density[start:stop], global_gradient[start:stop], zero[start:stop]

    correction = integrate_effective_matrix_blocks(
        mol, coarse_coords, coarse_weights, "PBE", total_provider, global_provider)
    del (total_provider, global_provider, total_density, total_gradient,
         global_density, global_gradient, local_hartree, zero)
    synchronize_gpu()
    cp.get_default_memory_pool().free_all_blocks()
    matrix_before_fine = time.perf_counter() - matrix_start

    fine_grid_start = time.perf_counter()
    fine_grids, fine_coords, fine_weights = make_gpu_grid(mol, args.grid_level)
    timings["fine_grid_seconds"] = time.perf_counter() - fine_grid_start
    print(f"Model fine grid: {timings['fine_grid_seconds']:.2f} s "
          f"({len(fine_coords)} points)", flush=True)
    matrix_after_fine_start = time.perf_counter()

    fine_inference = 0.0

    def fine_provider(start: int, stop: int, device_coords: Any) -> tuple[Any, Any, Any]:
        nonlocal fine_inference
        t0 = time.perf_counter()
        density, gradient = evaluator.gaussian_evaluator.evaluate_density_gradient_gpu(
            fine_coords[start:stop], device_coords=device_coords)
        synchronize_gpu()
        fine_inference += time.perf_counter() - t0
        return density, gradient, cp.zeros(stop - start, dtype=cp.float64)

    global_xc = integrate_effective_matrix_blocks(
        mol, fine_grids.coords, fine_grids.weights, "PBE", fine_provider)
    del fine_provider
    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    hcore += global_j
    hcore += correction
    hcore += global_xc
    fock = cp.asarray(hcore)
    overlap_gpu = cp.asarray(overlap)
    del evaluator, global_j, correction, global_xc
    cp.get_default_memory_pool().free_all_blocks()
    synchronize_gpu()
    matrix_elapsed = matrix_before_fine + time.perf_counter() - matrix_after_fine_start
    timings["fine_density_inference_seconds"] = fine_inference
    timings["density_inference_seconds"] = (
        timings["coarse_density_inference_seconds"] + fine_inference)
    timings["matrix_construction_seconds"] = matrix_elapsed - fine_inference
    print(f"Hybrid matrix: {timings['matrix_construction_seconds']:.2f} s; "
          f"fine density: {fine_inference:.2f} s", flush=True)

    diagonal_start = time.perf_counter()
    _, coefficients = eigh(fock, overlap_gpu)
    occupied = coefficients[:, :mol.nelectron // 2]
    dm = 2.0 * occupied @ occupied.T
    dm = 0.5 * (dm + dm.T)
    if not bool(cp.isfinite(dm).all()):
        raise FloatingPointError("Initial density matrix contains nonfinite values")
    timings["initial_dm_electron_count"] = float(cp.einsum("ij,ji->", dm, overlap_gpu).get())
    synchronize_gpu()
    timings["diagonalization_seconds"] = time.perf_counter() - diagonal_start
    print(f"Hybrid diagonalization: {timings['diagonalization_seconds']:.2f} s", flush=True)
    return dm, timings, fine_grids, fine_coords, fine_weights


def run_scf(mf: Any, dm0: Any | None, backend: str) -> dict[str, Any]:
    if backend == "gpu4pyscf":
        import cupy as cp

        synchronize_gpu()
    start = time.perf_counter()
    if dm0 is None:
        energy = mf.kernel()
    else:
        energy = mf.kernel(dm0=cp.asarray(dm0) if backend == "gpu4pyscf" else dm0)
    if backend == "gpu4pyscf":
        synchronize_gpu()
    elapsed = time.perf_counter() - start
    if hasattr(energy, "get"):
        energy = energy.get()
    return {
        "scf_seconds": elapsed,
        "energy_hartree": float(energy),
        "converged": bool(mf.converged),
        "iterations": int(mf._wallclock_cycles),
        "scf_grid_points": len(mf.grids.coords),
    }


def run_model_path(atoms: list[Any], model: Any, device: Any,
                   args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    setup_start = start
    mol = make_mol(atoms, args.basis)
    mf = make_rks(mol, args.model_scf_backend, args)
    setup_seconds = time.perf_counter() - setup_start

    coarse_grid_start = time.perf_counter()
    coarse_grids, coarse_coords, coarse_weights = make_gpu_grid(mol, 0)
    coarse_grid_points = len(coarse_coords)
    del coarse_grids
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    coarse_grid_seconds = time.perf_counter() - coarse_grid_start
    print(f"Model coarse grid: {coarse_grid_seconds:.2f} s "
          f"({coarse_grid_points} points)", flush=True)
    dm, timings, fine_grids, fine_coords, fine_weights = hybrid_initial_dm(
        mol, model, device, args, (coarse_coords, coarse_weights))
    grid_seconds = coarse_grid_seconds + timings["fine_grid_seconds"]

    reuse_start = time.perf_counter()
    if args.model_scf_backend == "gpu4pyscf":
        mf.grids = fine_grids
    else:
        from pyscf.dft.gen_grid import Grids

        dm = cp.asnumpy(dm)
        grids = Grids(mol)
        grids.level = args.grid_level
        grids.coords = fine_coords
        grids.weights = fine_weights
        mf.grids = grids
    reuse_seconds = time.perf_counter() - reuse_start
    scf = run_scf(mf, dm, args.model_scf_backend)
    print(f"Model SCF: {scf['scf_seconds']:.2f} s, "
          f"converged={scf['converged']}", flush=True)
    total = time.perf_counter() - start
    return {
        "backend": args.model_scf_backend,
        "grid_seconds": grid_seconds,
        "coarse_grid_seconds": coarse_grid_seconds,
        "coarse_grid_points": coarse_grid_points,
        "fine_grid_points": len(fine_coords),
        "setup_seconds": setup_seconds,
        "grid_reuse_setup_seconds": reuse_seconds,
        **timings,
        **scf,
        "total_seconds": total,
        "fine_grid_reused_for_scf": True,
        "nao": mol.nao_nr(),
    }


def run_miniao_path(atoms: list[Any], args: argparse.Namespace) -> dict[str, Any]:
    start = time.perf_counter()
    mol = make_mol(atoms, args.basis)
    mf = make_rks(mol, args.miniao_backend, args)
    mf.init_guess = "minao"
    setup_seconds = time.perf_counter() - start
    if mf.grids.coords is not None:
        raise RuntimeError("MINAO grid was unexpectedly prebuilt")
    scf = run_scf(mf, None, args.miniao_backend)
    print(f"MINAO SCF: {scf['scf_seconds']:.2f} s, "
          f"converged={scf['converged']}", flush=True)
    return {
        "backend": args.miniao_backend,
        "setup_seconds": setup_seconds,
        **scf,
        "total_seconds": time.perf_counter() - start,
        "grid_built_independently": True,
        "nao": mol.nao_nr(),
    }


def main() -> None:
    args = parse_args()
    from pyscf import lib

    lib.num_threads(args.threads)
    atoms = read_xyz(args.xyz)
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "xyz": str(args.xyz.resolve()),
        "natm": len(atoms),
        "elements": dict(Counter(symbol for symbol, _ in atoms)),
        "basis": args.basis,
        "xc": "PBE",
        "charge": 0,
        "spin": 0,
        "grid_level": args.grid_level,
        "hybrid_coarse_grid_level": 0,
        "density_fit": False,
        "conv_tol": args.conv_tol,
        "max_cycle": args.max_cycle,
        "threads": args.threads,
        "model_checkpoint": None if args.miniao_only else str(args.checkpoint.resolve()),
    }
    if not args.miniao_only:
        startup_start = time.perf_counter()
        import cupy as cp
        import torch

        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Hybrid density construction requires a CUDA device")
        torch.cuda.set_device(device)
        activate_cupy_device(str(device))
        cp.cuda.get_current_stream().synchronize()
        load_start = time.perf_counter()
        model = load_model(args.checkpoint, load_fixed_parameters(args.fixed_parameter_dir), device)
        synchronize_gpu()
        result["model_load_seconds"] = time.perf_counter() - load_start
        result["model_startup_seconds"] = time.perf_counter() - startup_start
        try:
            result["model"] = run_model_path(atoms, model, device, args)
        except Exception as exc:
            result["model"] = {"error": f"{type(exc).__name__}: {exc}",
                               "traceback": traceback.format_exc()}
            print(f"Model path failed: {exc}", file=sys.stderr, flush=True)
        del model
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()

    try:
        result["miniao"] = run_miniao_path(atoms, args)
    except Exception as exc:
        result["miniao"] = {"error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc()}
        print(f"MINAO path failed: {exc}", file=sys.stderr, flush=True)

    model_result = result.get("model", {})
    baseline = result.get("miniao", {})
    if "total_seconds" in model_result:
        result["model_cold_total_seconds"] = (
            result["model_startup_seconds"] + model_result["total_seconds"])
    if (model_result.get("converged") and baseline.get("converged")):
        result["energy_difference_hartree"] = (
            model_result["energy_hartree"] - baseline["energy_hartree"])
        result["energy_agreement_within_1e-5_hartree"] = (
            abs(result["energy_difference_hartree"]) <= 1e-5)
        result["warm_speedup"] = baseline["total_seconds"] / model_result["total_seconds"]
        result["cold_speedup"] = baseline["total_seconds"] / result["model_cold_total_seconds"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if "error" in result.get("model", {}) or "error" in result["miniao"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
