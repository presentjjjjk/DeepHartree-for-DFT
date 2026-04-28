"""
spectrum.py — Batch calculate dipole moment trajectory from MD trajectory

Main logic:
    1. Read ASE MD trajectory (.traj or .xyz)
    2. Predict density matrix frame-by-frame using DeepHartree model (NonSCFCalculator)
    3. Calculate dipole moment μ(t) for each frame based on density matrix
    4. Save results to dipole_trajectory.npy, subsequent analysis done by analyze_ir.py
"""

import argparse
import sys
import os
import time
import numpy as np


# ──────────────────────────────────────────────────────────────
# Path Settings
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LARGE_MOL_DIR  = os.path.join(SCRIPT_DIR, "..", "large_molecules_energy")
ENERGY_BAR_DIR = os.path.join(SCRIPT_DIR, "..", "energy_barrier")
sys.path.insert(0, LARGE_MOL_DIR)
sys.path.insert(0, ENERGY_BAR_DIR)

# gpu4pyscf must be imported before torch
import gpu4pyscf
import torch
import cupy as cp
from pyscf import gto, lib
from nonscf_calculator import NonSCFCalculator, compute_dipole

lib.num_threads(32)

def ase_atoms_to_pyscf(atoms, basis: str = "def2-tzvp",
                        charge: int = 0, spin: int = 0) -> gto.Mole:
    atom_list = [(sym, tuple(pos)) for sym, pos in
                 zip(atoms.get_chemical_symbols(), atoms.get_positions())]
    mol = gto.M(
        atom=atom_list,
        basis=basis,
        charge=charge,
        spin=spin,
        unit='Angstrom',
        verbose=0,
    )
    return mol

def run_spectrum_calculation(
    frames,
    calculator: NonSCFCalculator,
    basis: str = "def2-tzvp",
    charge: int = 0,
    spin: int = 0,
) -> np.ndarray:
    """
    Calculate dipole moment (IR) for each frame.
    """
    dipoles = []
    
    N = len(frames)
    for i, atoms in enumerate(frames):
        t0 = time.time()
        mol = ase_atoms_to_pyscf(atoms, basis=basis, charge=charge, spin=spin)
        
        # DeepHartree inference to get density matrix
        res = calculator.compute_energy(mol)
        dm_np = res['dm_np']
        
        # Calculate dipole moment (for IR)
        dipole_d, _ = compute_dipole(mol, dm_np)
        dipoles.append(dipole_d)

        elapsed = time.time() - t0
        mag = float(np.linalg.norm(dipole_d))
        print(f"  Frame {i+1:>4d}/{N}  |μ|={mag:.4f} D ({elapsed:.1f} s)")

        # Free GPU VRAM
        del res
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()

    return np.array(dipoles)

def parse_args():
    parser = argparse.ArgumentParser(description="DeepHartree Dipole Trajectory Extraction Tool")
    parser.add_argument("--traj",         required=True, help="Trajectory file (.traj / .xyz)")
    parser.add_argument("--charge",       type=int, default=0)
    parser.add_argument("--spin",         type=int, default=0)
    parser.add_argument("--basis",        default="def2-tzvp")
    parser.add_argument("--xc",           default="pbe")
    parser.add_argument("--grid-level",   type=int, default=3)
    parser.add_argument("--base-model",   default=os.path.join(ENERGY_BAR_DIR, "best_model.pth"))
    parser.add_argument("--model-batch-size", type=int, default=30000)
    parser.add_argument("--grid-batch-size",  type=int, default=500000)
    parser.add_argument("--stride",       type=int, default=2, help="Trajectory stride (read every N frames)")
    parser.add_argument("--max-frames",   type=int, default=None)
    parser.add_argument("--output-name",   default="dipole_trajectory.npy")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"\n{'='*70}")
    print(f"  DeepHartree Dipole Trajectory Extraction (IR)")
    print(f"  Trajectory : {args.traj}")
    print(f"  Basis/XC   : {args.basis} / {args.xc}")
    print(f"{'='*70}\n")

    # 1. Read trajectory
    from ase.io import read as ase_read
    all_frames = ase_read(args.traj, index=":")
    frames = all_frames[::args.stride]
    if args.max_frames is not None:
        frames = frames[:args.max_frames]
    
    # 2. Initialize calculator
    calculator = NonSCFCalculator(
        model_path=os.path.abspath(args.base_model),
        xc=args.xc,
        grid_level=args.grid_level,
        model_batch_size=args.model_batch_size,
        grid_batch_size=args.grid_batch_size,
        verbose=0
    )

    # 3. Calculate IR dipole moment
    dipoles = run_spectrum_calculation(
        frames, calculator, 
        basis=args.basis, charge=args.charge, spin=args.spin
    )

    # 4. Save
    np.save(args.output_name, dipoles)
    
    print(f"\n[Done] Task completed:")
    print(f"  - IR trajectory saved to: {args.output_name} {dipoles.shape}")
    print(f"For subsequent analysis, please use analyze_ir.py")

if __name__ == "__main__":
    main()


