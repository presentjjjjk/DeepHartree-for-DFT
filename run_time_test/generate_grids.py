# this file is used to generate molecular grids for integral calculation

import numpy as np
from pyscf import dft,scf
import cupy as cp
from gpu4pyscf.dft import numint as gpu_numint
from gpu4pyscf.lib import cupy_helper

def generate_grid_points(mol, grid_level=5):
    """Generate grid points around the molecule for density calculation"""
    # Create DFT grid
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    
    return grids.coords, grids.weights

def density_to_dm(mol, coords, weights, hartree_potential,
                  density_values, density_gradient,
                  h_core=None, s_ovlp=None, ni=None):
    """
    Calculate density matrix and total energy from density and potential on grids (GGA functional version, GPU accelerated)
    ...
    """
    
    nelec = mol.nelectron
    nocc = nelec // 2
    nao = mol.nao_nr()
    n_grids = len(coords)

    if h_core is None:
        h_core = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    if s_ovlp is None:
        s_ovlp = mol.intor('int1e_ovlp')
        
    # === Compute XC energy density and functional derivatives on CPU ===
    # Note: eval_xc runs on CPU since the network-predicted density is already a Numpy array
    # eval_xc is fast compared to integrals, no need for GPU
    if ni is None:
        ni = dft.numint.NumInt()
        
    rho = np.zeros((4, n_grids))
    rho[0] = density_values
    rho[1] = density_gradient[:, 0]  # ∂ρ/∂x
    rho[2] = density_gradient[:, 1]  # ∂ρ/∂y
    rho[3] = density_gradient[:, 2]  # ∂ρ/∂z

    exc, vxc_tuple = ni.eval_xc('pbe', rho, spin=0, deriv=1)[:2]
    v_rho = vxc_tuple[0]
    v_sigma = vxc_tuple[1]

    # === GPU-accelerated numerical integration (build V_eff matrix) ===
    # 1. Prepare weights and correction vectors, transfer to GPU
    w = weights
    h_and_vrho = (hartree_potential + v_rho) * 0.5  # multiply by 0.5 due to final symmetrization
    
    # Build wv matrix: wv[0] is scalar potential correction, wv[1:4] are GGA gradient corrections
    wv = np.empty((4, n_grids))
    wv[0] = w * h_and_vrho
    wv[1] = w * 2.0 * v_sigma * density_gradient[:, 0]
    wv[2] = w * 2.0 * v_sigma * density_gradient[:, 1]
    wv[3] = w * 2.0 * v_sigma * density_gradient[:, 2]

    # Replace NaN/inf from tiny densities or inaccurate model predictions with 0
    np.nan_to_num(wv, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # Pre-transfer all data to GPU, use float32 to speed up matrix multiplication
    wv_all = cp.asarray(wv, dtype=cp.float32)
    coords_all = cp.asarray(coords)

    # 2. Initialize gpu4pyscf NumInt
    gpu_ni = gpu_numint.NumInt()
    
    # Accumulation buffer also uses float32
    mat_cp = cp.zeros((nao, nao), dtype=cp.float32)
    n_grids = len(coords)
    batch_size = 5000  # <--- CRITICAL: Minimize batch so GPU eval_ao triggers spatial screening
    
    for i0 in range(0, n_grids, batch_size):
        i1 = min(i0 + batch_size, n_grids)
        coords_batch = coords_all[i0:i1]
        wv_batch = wv_all[:, i0:i1]
        
        # Get current batch AO (4, batch_size, N_ao)
        ao_cp = gpu_ni.eval_ao(mol, coords_batch, deriv=1)
        
        # Convert to float32 to trigger Tensor Cores acceleration
        ao_f32 = ao_cp.astype(cp.float32)
        
        # aow = sum_{i=0}^3 ao_i * wv_i 
        aow_cp = ao_f32 * wv_batch[:, :, cp.newaxis]
        aow_sum_cp = cp.sum(aow_cp, axis=0) # (batch_size, N_ao)
        
        # Accumulate to main matrix
        mat_cp += cp.dot(ao_f32[0].T, aow_sum_cp)
        
        # Free current batch VRAM
        del coords_batch, wv_batch, ao_cp, ao_f32, aow_cp, aow_sum_cp
    
    # Symmetrize
    mat_cp = mat_cp + mat_cp.T
    
    # Transfer integral matrix from GPU to CPU, convert to float64 for SCF diagonalization
    mat = mat_cp.get().astype(np.float64)
    
    # Free GPU VRAM
    del mat_cp
    cp.get_default_memory_pool().free_all_blocks()

    # === Build Fock matrix and diagonalize (CPU) ===
    # Matrix dimension (N_ao, N_ao) is small (a few thousand), CPU diagonalization is not a bottleneck
    H_final = h_core + mat
    orbital_energies, c_final = scf.hf.eig(H_final, s_ovlp)
    dm_final = 2 * c_final[:,:nocc] @ c_final[:,:nocc].T

    return dm_final, orbital_energies, c_final, exc


