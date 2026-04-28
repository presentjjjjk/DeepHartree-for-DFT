"""
spectrum_xtb.py — Fast evaluation of dipole trajectory using xTB

Main logic:
    1. Read ASE MD trajectory (.traj or .xyz)
    2. Use xTB method for dipole moment evaluation
    3. Save results to dipole_trajectory_xtb.npy
"""

import argparse
import os
os.environ["OMP_NUM_THREADS"] = "32" # Or your CPU core count
os.environ["MKL_NUM_THREADS"] = "32"
import time
import numpy as np
from ase.io import read as ase_read
from xtb.ase.calculator import XTB


def run_xtb_calculation(frames):
    """
    Calculate dipole moment for each frame using xTB.
    """
    dipoles = []
    
    # Initialize xTB calculator
    calc = XTB(method="GFN2-XTB")
    
    N = len(frames)
    print(f"Starting xTB dipole calculations for {N} frames...")
    
    for i, atoms in enumerate(frames):
        t0 = time.time()
        
        # Bind calculator and get dipole moment (Unit: Debye)
        atoms.calc = calc
        try:
            dipole_d = atoms.get_dipole_moment()
            dipoles.append(dipole_d)
        except Exception as e:
            print(f"  Error at frame {i}: {e}")
            dipoles.append(np.zeros(3))

        elapsed = time.time() - t0
        mag = float(np.linalg.norm(dipole_d))
        
        if (i + 1) % 10 == 0 or i == 0 or i == N - 1:
            print(f"  Frame {i+1:>4d}/{N}  |μ|={mag:.4f} D ({elapsed*1000:.1f} ms)")

    return np.array(dipoles)

def parse_args():
    parser = argparse.ArgumentParser(description="xTB Dipole Trajectory Extraction Tool")
    parser.add_argument("--traj",         required=True, help="Trajectory file (.traj / .xyz)")
    parser.add_argument("--stride",       type=int, default=2, help="Trajectory stride")
    parser.add_argument("--max-frames",   type=int, default=None)
    parser.add_argument("--output-name",   default="dipole_trajectory_xtb.npy")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"\n{'='*70}")
    print(f"  xTB Dipole Trajectory Extraction")
    print(f"  Trajectory : {args.traj}")
    print(f"{'='*70}\n")

    # 1. Read trajectory
    print(f"Reading trajectory {args.traj}...")
    all_frames = ase_read(args.traj, index=":")
    frames = all_frames[::args.stride]
    if args.max_frames is not None:
        frames = frames[:args.max_frames]
    
    # 2. Calculate IR dipole moment
    dipoles = run_xtb_calculation(frames)

    # 3. Save
    np.save(args.output_name, dipoles)
    
    print(f"\n[Done] Task completed:")
    print(f"  - xTB IR trajectory saved to: {args.output_name} {dipoles.shape}")
    print(f"For subsequent analysis, please use analyze_ir.py --data {args.output_name}")

if __name__ == "__main__":
    main()
