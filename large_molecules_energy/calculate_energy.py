# Large Molecule KS Energy Calculation Main Program
#
# Supports two input methods:
#   1. SMILES string → Automatic 3D coordinate generation
#   2. Direct atom coordinate list input
#
# Uses DeepHartree model to predict density, leveraging gpu4pyscf density fitting for non-SCF energy calculation

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'energy_barrier'))

from pyscf import gto, lib
from smiles_to_3d import smiles_to_atoms, get_charge_and_spin
from nonscf_calculator import NonSCFCalculator, compute_dipole, compute_dipole_from_rho
from pyscf import dft
from pyscf.tools import molden
import cupy as cp

lib.num_threads(32)


def to_np(arr):
    """Uniformly convert CuPy arrays or NumPy arrays to NumPy arrays"""
    return arr.get() if hasattr(arr, 'get') else arr


def mol_formula(mol):
    """Build molecular formula string from mol object, compatible with old PySCF versions"""
    from collections import Counter
    counts = Counter(mol.atom_pure_symbol(i) for i in range(mol.natm))
    return ''.join(f'{e}{c}' if c > 1 else e for e, c in sorted(counts.items()))


# ============================================================
# Configuration Area: Modify here to switch input methods
# ============================================================
# Method 1: Using SMILES
smiles ='CCO'
# ethanol: CCO
# Caffeine:CN1C=NC2=C1C(=O)N(C(=O)N2C)C
# Folic Acid:C1=CC(=CC=C1C(=O)N[C@@H](CCC(=O)O)C(=O)O)NCC2=CN=C3C(=N2)C(=O)NC(=N3)N
# Tetraphenylporphyrin:C1=CC=C(C=C1)C2=C3C=CC(=C(C4=NC(=C(C5=CC=C(N5)C(=C6C=CC2=N6)C7=CC=CC=C7)C8=CC=CC=C8)C=C4)C9=CC=CC=C9)N3
# Paclitaxel:CC1=C2[C@H](C(=O)[C@@]3([C@H](C[C@@H]4[C@]([C@H]3[C@@H]([C@@](C2(C)C)(C[C@@H]1OC(=O)[C@@H]([C@H](C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C
# Chignolin:"C[C@@H](O)[C@H](NC(=O)CNC(=O)[C@@H](NC(=O)[C@H](CCC(=O)O)NC(=O)[C@@H]1CCCN1C(=O)[C@H](CC(=O)O)NC(=O)[C@H](Cc1ccc(O)cc1)NC(=O)CN)[C@@H](C)O)C(=O)N[C@@H](Cc1c[nH]c2ccccc12)C(=O)NCC(=O)O" 
# Valinomycin:C[C@H]1C(=O)N[C@H](C(=O)O[C@@H](C(=O)N[C@@H](C(=O)O[C@H](C(=O)N[C@H](C(=O)O[C@@H](C(=O)N[C@@H](C(=O)O[C@H](C(=O)N[C@H](C(=O)O[C@@H](C(=O)N[C@@H](C(=O)O1)C(C)C)C(C)C)C(C)C)C)C(C)C)C(C)C)C(C)C)C)C(C)C)C(C)C)C(C)C

NUM_CONFS = 100  # Number of conformation searches

# Method 2: Using XYZ file list (if you run directly in the editor, you can write the filename/path here)
# If this list is not empty, it will prioritize calculating these xyz files instead of the smiles above.
xyz_files_list = [
    # "Ethanol.xyz",
    # "Caffeine.xyz",
    # "Folic_Acid.xyz",
    # "Tetraphenylporphyrin.xyz",
    # "Paclitaxel.xyz",
    # "Chignolin.xyz",
    # "Valinomycin.xyz",
]

# Common configuration
BASIS = 'def2-tzvp'
XC = 'PBE'
GRID_LEVEL = 3
# Model weight path
BASE_MODEL_PATH = "../energy_barrier/best_model.pth"


def compute_for_mol(mol, calculator):
    """Perform Model and DFT calculations for a single molecule"""
    # ---- DeepHartree Non-SCF energy calculation ----
    calc_results = calculator.compute_energy(mol)
    e_model = calc_results['e_tot']
    dm_model = calc_results['dm']
    if 'mf' in calc_results:
        del calc_results['mf']
    print(f"Energy of model: {e_model:.10f}")

    import torch
    import cupy as cp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()    
    cp.get_default_pinned_memory_pool().free_all_blocks()

    mf_dft_origin = dft.RKS(mol).density_fit().to_gpu()
    mf_dft_origin.xc = XC
    mf_dft_origin.grids.level = GRID_LEVEL
    mf_dft_origin.verbose = 4
    mf_dft_origin.kernel()
    
    # Save DFT origin mf as molden file
    mf_cpu = mf_dft_origin.to_cpu()
    molden_file = f'{mol_formula(mol)}_dft_origin.molden'
    molden.from_mo(mol, molden_file, mf_cpu.mo_coeff, occ=mf_cpu.mo_occ, ene=mf_cpu.mo_energy)
    print(f"[Molden] DFT origin mf saved to {molden_file}")
    del mf_cpu
    
    del mf_dft_origin
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    
    mf_dft = dft.RKS(mol).density_fit().to_gpu()
    mf_dft.xc = XC
    mf_dft.grids.level = GRID_LEVEL
    mf_dft.verbose = 4
    mf_dft.kernel(dm0=dm_model)
    
    e_dft = mf_dft.e_tot
    
    # Extract DFT reference components
    dm_ref = mf_dft.make_rdm1() # Already cupy array (if gpu4pyscf)
    t_matrix = mol.intor('int1e_kin')
    v_nuc_matrix = mol.intor('int1e_nuc')
    
    # Note: GPU array needs to be converted
    dm_ref_np = to_np(dm_ref)
    
    # If calculated on CPU, dm_ref is automatically numpy, otherwise it's cupy
    # Extract Coulomb (J) and XC energies from scf_summary (PySCF standard method)
    e_coul_dft = float(mf_dft.scf_summary.get('coul', 0))
    e_xc_dft = float(mf_dft.scf_summary.get('xc', 0))

    dft_results = {
        'e_tot': float(e_dft),
        'e_harris': float(e_dft), # For converged DFT, Harris energy equals KS energy
        'e_kin': float(np.sum(dm_ref_np * t_matrix)),
        'e_nuc': float(np.sum(dm_ref_np * v_nuc_matrix)),
        'e_coul': e_coul_dft,
        'e_xc': e_xc_dft,
        'e_nuc_nuc': float(mf_dft.energy_nuc()),
        'n_elec': mol.nelectron,
        'mf': mf_dft,
        'dm_np': dm_ref_np   # CPU numpy density matrix, for dipole moment computation
    }

    return calc_results, dft_results


# ============================================================
# Main Program
# ============================================================
def process_molecule(mol, calculator, mol_name, smiles_str="N/A"):
    # ---- Calculate energy ----
    print(f"\n[Start calculation] {mol_name}")
    print(f"  Atoms:      {mol.natm}")
    print(f"  Electrons:  {mol.nelectron}")
    print(f"  Charge:     {mol.charge}")
    res_m, res_d = compute_for_mol(mol, calculator)
    
    e_model = res_m['e_tot']
    e_dft = res_d['e_tot']

    # ---- Calculate error ----
    err = abs(e_model - e_dft)
    rel_err = (err / abs(e_dft)) * 100 if e_dft != 0 else 0

    # ---- Output detailed results ----
    print("\n" + "=" * 80)
    print(f"{'Energy Components (Hartree)':^80}")
    print("=" * 80)
    print(f"{'Component':<20} | {'DeepHartree':>20} | {'DFT (Ref)':>20} | {'Diff':>15}")
    print("-" * 80)
    
    components = [
        ('Kinetic', 'e_kin'),
        ('Nuclear-Elec', 'e_nuc'),
        ('Coulomb (J)', 'e_coul'),
        ('XC', 'e_xc'),
        ('Nuclear-Nuc', 'e_nuc_nuc'),
        ('Total KS Energy', 'e_tot'),
        ('Total Harris', 'e_harris')
    ]
    
    for name, key in components:
        val_m = res_m[key]
        val_d = res_d[key]
        diff = val_m - val_d
        print(f"{name:<20} | {val_m:20.10f} | {val_d:20.10f} | {diff:15.6e}")
    
    err_harris = abs(res_m['e_harris'] - e_dft)
    print("-" * 80)
    print(f"  KS Absolute Error:     {err:20.10f} Hartree ({err * 627.509:.3f} kcal/mol)")
    print(f"  Harris Absolute Error: {err_harris:20.10f} Hartree ({err_harris * 627.509:.3f} kcal/mol)")
    
    # ---- Calculate NMAE (Normalized Mean Absolute Error) ----
    print("\n[Analyze Density] Calculating NMAE...")
    weights = res_m['weights']
    rho_model = res_m['rho_model']
    grid_coords = res_m['grid_coords']
    # Get DFT reference DM (CPU) and convert to CuPy array for GPU NMAE calculation
    dm_ref_cp = cp.asarray(res_d['mf'].make_rdm1())
    
    # Get gpu4pyscf numint
    from gpu4pyscf.dft import numint as gpu_numint
    gpu_ni = gpu_numint.NumInt()
    
    total_mae = 0.0
    batch_size = 100000
    n_grids = len(grid_coords)
    
    for i0 in range(0, n_grids, batch_size):
        i1 = min(i0 + batch_size, n_grids)
        coords_batch = cp.asarray(grid_coords[i0:i1])
        # Calculate AO (GPU) - Returns shape (ngrids, nao)
        ao_batch = gpu_ni.eval_ao(mol, coords_batch)
        # Calculate density (GPU) - Ensure consistent axes: rho(r) = sum_{mu,nu} AO_mu(r) * DM_mu,nu * AO_nu(r)
        # Vectorized format: rho = sum( (AO . DM) * AO, axis=1 )
        rho_dft_batch = cp.sum(cp.matmul(ao_batch, dm_ref_cp) * ao_batch, axis=1)
        
        # CPU accumulate MAE
        rho_dft = to_np(rho_dft_batch)
        weights_batch = weights[i0:i1]
        rho_model_batch = rho_model[i0:i1]
        
        total_mae += np.sum(weights_batch * np.abs(rho_model_batch - rho_dft))
        
        del coords_batch, ao_batch, rho_dft_batch
        cp.get_default_memory_pool().free_all_blocks()

    nmae = total_mae / mol.nelectron
    print(f"  Density NMAE:          {nmae:20.10f}")
    
    print(f"  Relative Error (KS):   {rel_err:20.6f}%")
    print("=" * 80)

    # ---- Calculate Dipole Moment and Compare ----
    print("\n[Dipole Moment Comparison]")
    dipole_grid_d,  dipole_grid_au  = compute_dipole_from_rho(mol, res_m['rho_model'], res_m['grid_coords'], res_m['weights'])
    dipole_model_d, dipole_model_au = compute_dipole(mol, res_m['dm_np'])
    dipole_dft_d,   dipole_dft_au   = compute_dipole(mol, res_d['dm_np'])

    mag_grid  = float(np.linalg.norm(dipole_grid_d))
    mag_model = float(np.linalg.norm(dipole_model_d))
    mag_dft   = float(np.linalg.norm(dipole_dft_d))
    
    diff_grid_ref_d = dipole_grid_d - dipole_dft_d
    diff_dm_ref_d   = dipole_model_d - dipole_dft_d

    print(f"{'':20} | {'Model (Grid)':>15} | {'Model (DM)':>15} | {'DFT (Ref)':>15}")
    print("-" * 80)
    labels = ['Dipole X (D)', 'Dipole Y (D)', 'Dipole Z (D)']
    for label, mu_g, mu_m, mu_d in zip(labels, dipole_grid_d, dipole_model_d, dipole_dft_d):
        print(f"{label:<20} | {mu_g:15.6f} | {mu_m:15.6f} | {mu_d:15.6f}")
    print("-" * 80)
    print(f"{'|Dipole| (D)':<20} | {mag_grid:15.6f} | {mag_model:15.6f} | {mag_dft:15.6f}")
    print("-" * 80)
    print(f"{'Vector Diff Norm':<20} | {np.linalg.norm(diff_grid_ref_d):15.6e} | {np.linalg.norm(diff_dm_ref_d):15.6e} | {'-':>15}")
    print(f"{'Scalar Diff (|mu|)':<20} | {mag_grid - mag_dft:15.6e} | {mag_model - mag_dft:15.6e} | {'-':>15}")
    print("=" * 80)

    # ---- Save results to file ----
    result_file = f'{mol_name}_energy_result.txt'
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f"SMILES: {smiles_str}\n")
        f.write(f"Atoms: {mol.natm}, Electrons: {mol.nelectron}, Functional: {XC}\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Component':<20} | {'DeepHartree':>20} | {'DFT (Ref)':>20} | {'Diff':>15}\n")
        f.write("-" * 80 + "\n")
        for name, key in components:
            val_m = res_m[key]
            val_d = res_d[key]
            diff = val_m - val_d
            f.write(f"{name:<20} | {val_m:20.10f} | {val_d:20.10f} | {diff:15.6e}\n")
        f.write("-" * 80 + "\n")
        f.write(f"  KS Absolute Error:     {err:20.10f} Hartree\n")
        f.write(f"  Harris Absolute Error: {err_harris:20.10f} Hartree\n")
        f.write(f"  Density NMAE:          {nmae:20.10f}\n")
        f.write(f"  Relative Error (KS):   {rel_err:20.6f}%\n")
        f.write("\n[Dipole Moment Comparison (Debye)]\n")
        f.write(f"{'':20} | {'Model (Grid)':>15} | {'Model (DM)':>15} | {'DFT (Ref)':>15}\n")
        f.write("-" * 80 + "\n")
        for label, mu_g, mu_m, mu_d in zip(labels, dipole_grid_d, dipole_model_d, dipole_dft_d):
            f.write(f"{label:<20} | {mu_g:15.6f} | {mu_m:15.6f} | {mu_d:15.6f}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'|Dipole| (D)':<20} | {mag_grid:15.6f} | {mag_model:15.6f} | {mag_dft:15.6f}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Vector Diff Norm':<20} | {np.linalg.norm(diff_grid_ref_d):15.6e} | {np.linalg.norm(diff_dm_ref_d):15.6e} | {'-':>15}\n")
        f.write(f"{'Scalar Diff (|mu|)':<20} | {mag_grid - mag_dft:15.6e} | {mag_model - mag_dft:15.6e} | {'-':>15}\n")

def main():
    import sys
    
    # ---- Load Calculator ----
    base_abs_path = os.path.abspath(BASE_MODEL_PATH)
    calculator = NonSCFCalculator(
        model_path=base_abs_path, 
        xc=XC, 
        grid_level=GRID_LEVEL,
        model_batch_size=5000,
        grid_batch_size=50000
    )

    # Try to read parameters from command line first
    xyz_files = [arg for arg in sys.argv[1:] if arg.endswith('.xyz')]

    # If no command line arguments (e.g. running directly via IDE Run button), take list from config area
    if len(xyz_files) == 0:
        if 'xyz_files_list' in globals() and xyz_files_list:
            xyz_files = [f for f in xyz_files_list if os.path.exists(f)]

    if len(xyz_files) > 0:
        for xyz_file in xyz_files:
            print(f"\n[Reading XYZ] {xyz_file}")
            # Default charge=0, spin=0. Can be further processed if filename contains related info, directly read xyz here
            mol = gto.M(atom=xyz_file, basis=BASIS)
            mol_name = os.path.splitext(os.path.basename(xyz_file))[0]
            process_molecule(mol, calculator, mol_name, smiles_str="N/A (XYZ)")
    else:
        # ---- Get molecular coordinates of a single best conformation ----
        print(f"Input SMILES: {smiles}")
        print(f"Generating optimal conformation (Search count: {NUM_CONFS})...")
        atoms = smiles_to_atoms(smiles, num_confs=NUM_CONFS)
        charge, spin = get_charge_and_spin(smiles)

        # ---- Create PySCF molecule object ----
        mol = gto.M(atom=atoms, basis=BASIS, charge=charge, spin=spin)
        process_molecule(mol, calculator, "smiles_output", smiles_str=smiles)

if __name__ == "__main__":
    main()
