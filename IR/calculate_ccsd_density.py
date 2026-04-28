import os
import sys

# [Core Fix 3: Prevent CPU Trampling]
# Underlying threads must be set before importing numpy and pyscf!
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["VECLIB_MAXIMUM_THREADS"] = "16"
os.environ["NUMEXPR_NUM_THREADS"] = "16"

import argparse
import numpy as np
import ase.io
from tqdm import tqdm
import concurrent.futures
import multiprocessing as mp

import pyscf
from pyscf import gto, scf, cc, lib
from pyscf.cc import dfccsd

def calculate_single_frame(payload):
    """
    Calculation unit for independent process.
    Accepts atomic parameters, internally forcibly allocates 16 threads.
    """
    idx, symbols, pos, charge, spin = payload
    
    # Explicitly tell PySCF to use 16 threads
    lib.num_threads(16)
    
    atom_list = [f"{sym} {pos[i, 0]:.6f} {pos[i, 1]:.6f} {pos[i, 2]:.6f}" for i, sym in enumerate(symbols)]
    atom_str = "; ".join(atom_list)
    
    mol = gto.Mole()
    mol.basis = {'C': 'aug-ccpvdz', 'H': 'ccpvdz'}
    mol.charge = charge 
    mol.spin = spin   
    mol.verbose = 0 
    
    mol.max_memory = 10000
    
    mol.atom = atom_str
    # Explicitly mark input as Angstrom unit originally, PySCF will automatically convert to Bohr upon seeing this
    mol.unit = 'Angstrom'
    mol.build()
    
    mf = scf.RHF(mol).density_fit()
    mf.verbose = 0
    mf.kernel()
    
    if not mf.converged:
        return idx, None
        
    mycc = dfccsd.RCCSD(mf)
    mycc.verbose = 0
    mycc.kernel()
    
    if not mycc.converged:
        return idx, None
        
    # Solve Lambda equation to get density matrix
    mycc.solve_lambda() 
    dm1_mo = mycc.make_rdm1()
    
    # Convert back to AO space
    dm1_ao = np.linalg.multi_dot([mf.mo_coeff, dm1_mo, mf.mo_coeff.T])
    
    # Extract target dipole moment
    dipole = mf.dip_moment(mol, dm1_ao, unit='Debye', verbose=0)
    z_array = np.array([pyscf.data.elements.charge(sym) for sym in symbols])
    
    frame_data = {
        "z": z_array,
        "pos": pos,  # Store original pure Angstrom physical configuration
        "dipole": dipole
    }
    
    return idx, frame_data

def main():
    parser = argparse.ArgumentParser(description="Use CCSD to perform 96-core massive parallel single-point calculations based on pre-selected trajectories.")
    parser.add_argument("--traj", type=str, default="fps_500_structures_toluene.traj", help="Input trajectory file")
    parser.add_argument("--outdir", type=str, default="ccsd_dipole_data_toluene", help="Data output folder")
    parser.add_argument("--charge", type=int, default=0, help="Total molecular charge")
    parser.add_argument("--spin", type=int, default=0, help="Molecular unpaired electron spin")
    args = parser.parse_args()

    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)
    
    if not os.path.exists(args.traj):
        print(f"Error: Local trajectory file {args.traj} not found! Please generate FPS sampling file first.")
        sys.exit(1)

    sampled_frames = ase.io.read(args.traj, index=':')
    print(f"[*] A total of {len(sampled_frames)} independent structures captured for CCSD calculation.\n")

    # === Restore previously omitted key variable definitions and progress reading ===
    out_file = os.path.join(out_dir, "ccsd_dipoles.npy")
    if os.path.exists(out_file):
        all_results = np.load(out_file, allow_pickle=True).tolist()
    else:
        all_results = []

    start_idx = len(all_results)
    if start_idx >= len(sampled_frames):
        print("\n[+] Success! Full trajectory CCSD calculation has already been completed, no need to repeat.")
        return

    # Generate remaining tasks heap
    tasks = []
    for idx in range(start_idx, len(sampled_frames)):
        atoms = sampled_frames[idx]
        symbols = atoms.get_chemical_symbols()
        pos = atoms.get_positions()
        tasks.append((idx, symbols, pos, args.charge, args.spin))
    # ========================================================

    # ================= 6 Concurrent x 16 Threads =================
    max_workers = 6
    print(f"[*] 🚀 Starting extreme concurrency queue: Sync scheduling {max_workers} molecules")
    print(f"[*] Each molecule runs 16 threads PySCF acceleration independently, totaling a full load of 96 cores!")
    
    # Concurrency ticking is extremely prone to out-of-order, establish buffer zone to ensure strict sequence correspondence when persisting to disk
    pending_results = {}
    expected_idx = start_idx
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(calculate_single_frame, task): task[0] for task in tasks}
        
        for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=len(tasks), desc="Multi-core Concurrent CCSD Solving"):
            idx, frame_data = future.result()
            pending_results[idx] = frame_data
            
            # If an index that connects to the end of the main queue is received, write it and subsequent calculated fragments frantically
            while expected_idx in pending_results:
                all_results.append(pending_results.pop(expected_idx))
                expected_idx += 1
                
                # Perform disk save on every successful puzzle piece assembly to guarantee 100% progress retention under unexpected power failure
                np.save(out_file, all_results)

    print("\n[+] Success! Full 96-core full load array task CCSD calculation perfectly completed.")

if __name__ == '__main__':
    # [Core Fix 1: Prevent PySCF from Fork deadlock under Linux]
    # Placing spawn setting in the outermost __main__ protection block is the safest approach
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass
        
    main()