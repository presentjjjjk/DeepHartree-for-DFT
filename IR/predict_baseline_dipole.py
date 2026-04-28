import os
import sys
import numpy as np
import ase.io
from tqdm import tqdm
from pyscf import gto

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENERGY_BARRIER_DIR = os.path.join(SCRIPT_DIR, "..", "energy_barrier")
LARGE_MOL_DIR = os.path.join(SCRIPT_DIR, "..", "large_molecules_energy")

sys.path.insert(0, LARGE_MOL_DIR)
sys.path.insert(0, ENERGY_BARRIER_DIR)

# Import your specialized and customized large molecule grid integration system from the adjacent directory
from nonscf_calculator import NonSCFCalculator, compute_dipole

def main():
    traj_path = "fps_500_structures_toluene.traj"
    # Save to the same directory level as previous ccsd for easier subsequent two-channel merge reading
    out_dir = "wb97mv_gpu_dipole_data"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "baseline_dipoles.npy")
    
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Error: Local trajectory file not found {traj_path}")
        
    frames = ase.io.read(traj_path, index=":")
    print(f"[*] Successfully captured {len(frames)} original molecular structures for Baseline prediction.")
    
    model_path = os.path.join(ENERGY_BARRIER_DIR, "best_model.pth")
    print("[*] Loading DeepHartree and its attached GPU NumInt acceleration engine...")
    
    # Instantiate gradient-free grid calculator (grid_level 3 is sufficient, model standard support is 4)
    calculator = NonSCFCalculator(
        model_path, 
        grid_level=3, 
        xc='pbe', 
        model_batch_size=20000,
        grid_batch_size=100000,
        verbose=0
    )
    
    results = []
    # Enable resume from breakpoint: useful if it crashes midway due to unexpected CuPy memory peaks
    if os.path.exists(out_file):
        results = np.load(out_file, allow_pickle=True).tolist()
        print(f"[*] Residual progress detected locally, skipping the first {len(results)} frames.")
        
    for idx, atoms in tqdm(enumerate(frames), total=len(frames), desc="Predict Baseline"):
        if idx < len(results):
            continue
            
        symbols = atoms.get_chemical_symbols()
        pos = atoms.get_positions()
        
        atom_list = [f"{sym} {pos[i, 0]:.6f} {pos[i, 1]:.6f} {pos[i, 2]:.6f}" for i, sym in enumerate(symbols)]
        atom_str = "; ".join(atom_list)
        
        # PySCF is only used to borrow grid generation and provide Coulomb density framework
        mol = gto.Mole()
        mol.atom = atom_str
        # Forcibly use the standard scalar basis set that DeepHartree was fitted to during training
        mol.basis = 'def2-tzvp' 
        mol.charge = 0
        mol.spin = 0
        mol.verbose = 0
        mol.build()
        
        # First-order calculation: Model forward pass -> Get Hartree functional and grid charge -> Transform and assemble density matrix dm_np
        res = calculator.compute_energy(mol)
        dm_np = res['dm_np'] # This is a normal numpy float64 ndarray forcibly placed on cpu
        
        # Second-order calculation: Call matrix trace operation to subtract nuclear charge center bias and directly compute dipole moment
        dipole_debye, _ = compute_dipole(mol, dm_np)
        
        # Save baseline prediction vectors
        results.append(dipole_debye)
        np.save(out_file, results)

        # Forcibly unload cache entirely
        del mol, res, dm_np
        import gc
        gc.collect()

    print(f"\n[+] Success! Baseline Dipole prefix vector group packaged: {out_file}")

if __name__ == "__main__":
    main()
