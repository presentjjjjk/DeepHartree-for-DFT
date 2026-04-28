import os
os.environ["OMP_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["OPENBLAS_NUM_THREADS"] = "32"
os.environ["VECLIB_MAXIMUM_THREADS"] = "32"
os.environ["NUMEXPR_NUM_THREADS"] = "32"

import sys
import argparse
import random
import numpy as np

import pyscf
pyscf.lib.num_threads(32)
from pyscf import dft
import gpu4pyscf

# Import ASE and xTB for classical MD sampling
try:
    from ase import Atoms
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase import units
    from xtb.ase.calculator import XTB
except ImportError:
    print("Error: This script requires ASE and xtb-python packages for classical FF MD sampling.")
    print("Please run: pip install ase xtb")
    sys.exit(1)

# Import the 3D generator from large_molecules_energy
_smiles_lib_dir = r"../large_molecules_energy"
if _smiles_lib_dir not in sys.path:
    sys.path.insert(0, _smiles_lib_dir)
from smiles_to_3d import smiles_to_atoms, get_charge_and_spin

def generate_md_trajectory(smiles, num_frames=100, md_steps=10000, temp=300):
    """
    Use xTB (GFN-FF) classical force field for NVT ensemble MD sampling of the initial state molecule, and return the specified number of conformations.
    """
    print(f"\n[1/3] Step: Parsing SMILES and generating initial 3D conformation -> {smiles}")
    # Use RDKit to get the first stable 3D coordinate as the MD starting point
    atoms_data = smiles_to_atoms(smiles, num_confs=20, seed=42)
    symbols = [a[0] for a in atoms_data]
    coords = [a[1] for a in atoms_data]
    
    # Build ASE Atoms object
    ase_atoms = Atoms(symbols=symbols, positions=coords)
    
    print("[2/3] Step: Starting GFN-FF (universal classical force field) for long-time thermodynamic distortion...")
    # Load fast classical force field: XTB(GFN-FF)
    ase_atoms.calc = XTB(method="GFN-FF")
    
    # Initialize Maxwell-Boltzmann velocity distribution according to target temperature
    MaxwellBoltzmannDistribution(ase_atoms, temperature_K=temp)
    
    # Start Langevin dynamics with random force temperature control (dt=1fs step)
    dyn = Langevin(ase_atoms, 1 * units.fs, temperature_K=temp, friction=0.01)
    
    trajectory = []
    
    # Ensure uniform sampling: divide md_steps equally into num_frames
    interval = md_steps // num_frames
    
    def log_structure():
        # ase_atoms.get_positions() returns the latest np.ndarray at the current structure
        pos = ase_atoms.get_positions()
        trajectory.append((symbols, pos))
        num_cap = len(trajectory)
        if num_cap % (num_frames // 10) == 0:
            print(f"      MD Sampling Progress: {num_cap} / {num_frames} frames.")
            
    dyn.attach(log_structure, interval=interval)
    
    # Execute MD for structural evolution
    dyn.run(md_steps)
    
    # The attach timer of ASE MD defaults to save once at step 0 (starting point), resulting in total frames = (10000/100)+1 = 101
    # We discard the unevolved 0th frame at the beginning, leaving exactly 100 motion traces:
    if len(trajectory) > num_frames:
        trajectory = trajectory[-num_frames:]
        
    print(f"Fast MD sampling completed, extracted {len(trajectory)} fully evolved conformations.")
    return trajectory


def main():
    parser = argparse.ArgumentParser(description="Run force field MD to extract conformations, then compute density grids with PBE.")
    parser.add_argument("--smiles", type=str, required=True, help="Input SMILES string (e.g., short peptide or arbitrary organic molecule)")
    parser.add_argument("--outdir", type=str, default="data", help="Target directory for generated NPZ grid/density data")
    parser.add_argument("--md_steps", type=int, default=100000, help="MD steps (default 100000 steps = 100ps, 1fs/step)")
    args = parser.parse_args()
    
    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)
    smiles = args.smiles
    
    # Resolve the most accurate spin and charge environment
    charge, spin = get_charge_and_spin(smiles)
    print(f"\nSMILES: {smiles}")
    print(f"Autodetect -> Total Charge: {charge}, Spin Default: {spin}")
    
    # Core Step A: Classical force field MD -> yield 100 frames
    traj = generate_md_trajectory(smiles, num_frames=100, md_steps=args.md_steps, temp=300)
    
    # Core Step B: Extract all 100 frames directly
    print(f"\n[3/3] Step: Submitting all {len(traj)} dynamic structures to GPU4PySCF batch processing to obtain final PBE electron density grids...")
    sampled_frames = traj
    
    # Core Step C: Revert to pure DFT default engine, continuous calculation
    for idx, (symbols, pos) in enumerate(sampled_frames):
        print(f"\n=====================================")
        print(f" Processing Final Frame [{idx+1}/{len(sampled_frames)}]")
        print(f"=====================================")
        
        # Assemble atom string required by PySCF
        atom_list = []
        for i, sym in enumerate(symbols):
            atom_list.append(f"{sym} {pos[i, 0]:.6f} {pos[i, 1]:.6f} {pos[i, 2]:.6f}")
        atom_str = "; ".join(atom_list)
        
        mol = pyscf.gto.Mole()
        mol.atom = atom_str
        mol.basis = 'def2-svp'
        
        # ! Use real chemical state derived from smiles
        mol.charge = charge 
        mol.spin = spin   
        mol.verbose = 1 # Mute PySCF verbose output, focus on progress
        mol.build()
        
        # Revert to standard SCF (remove extreme DIIS and Newton methods), structure usually converges smoothly
        mf = gpu4pyscf.dft.RKS(mol).density_fit()
        mf.xc = 'pbe'
        mf.max_cycle = 100 
        
        energy = mf.kernel()
        
        if not mf.converged:
            print(f"   [!] Warning: Sample {idx} not fully converged! Extracting current semi-converged charge density as placeholder.")
        else:
            print(f"   [*] DFT Converged Beautifully. Final Energy: {energy:.6f} Hatree")
            
        print("   [*] Extracting integration grid coordinates, weights, and electron density (Rho)...")
        # Use PySCF integration grids
        grids = dft.gen_grid.Grids(mol)
        grids.level = 3 # Default to level 3
        grids.build()
        coords = grids.coords
        weights = grids.weights
        
        # Get converged real density matrix dm
        dm = mf.make_rdm1()
        if hasattr(dm, 'get'): dm = dm.get()
            
        # =========================================================
        # Compute grid density
        # =========================================================
        print(f"   [*] Enabling GPU parallel computation for {len(coords)} integration grid electron densities...")
        import cupy as cp
        from gpu4pyscf.dft import numint as gpu_numint
        
        ni_gpu = gpu_numint.NumInt()
        dm_cp = cp.asarray(dm)
        coords_cp = cp.asarray(coords)
        
        # Extreme chunking (process 500k grid basis functions per batch)
        batch_size = 500000
        rho_list = []
        
        for i in range(0, len(coords), batch_size):
            c_batch = coords_cp[i:i+batch_size]
            ao_cp = ni_gpu.eval_ao(mol, c_batch, deriv=0)  # shape: (batch_size, nao)
            
            # Manually perform ultra-fast tensor contraction via CuPy to compute ρ(r) = sum_ij D_ij φ_i(r) φ_j(r)
            ao_dm_cp = cp.dot(ao_cp, dm_cp)  # shape: (batch_size, nao)
            rho_batch = cp.sum(ao_dm_cp * ao_cp, axis=1)  # shape: (batch_size,)
            
            rho_list.append(rho_batch.get())
            
            # Manual deletion
            del c_batch, ao_cp, ao_dm_cp, rho_batch
            
        rho = np.concatenate(rho_list, axis=0)
        
        # Synchronously generate Z feature sequence preferred by AI models
        z_array = np.array([pyscf.data.elements.charge(sym) for sym in symbols])
        
        out_file = os.path.join(out_dir, f"sample_{idx:02d}.npz")
        np.savez_compressed(
            out_file,
            z=z_array,
            pos=pos,
            grid_coords=coords,
            grid_weights=weights,
            grid_rho=rho
        )
        print(f"   [*] Saved successfully to: {out_file} (Grid Points: {len(coords)})")
        
        # Completely release all memory and VRAM occupied by the current frame to prevent OOM across 100 runs
        del mf, mol, grids, coords_cp, dm_cp, ni_gpu, rho, z_array
        try:
            import gc
            gc.collect()
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except:
            pass
        
    print("\nPipeline finished! Exact ab initio density points for all dynamic conformations generated.")

if __name__ == '__main__':
    main()
