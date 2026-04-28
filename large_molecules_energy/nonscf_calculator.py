# Non-SCF KS Energy Calculator — Non-self-consistent Kohn-Sham energy calculation based on DeepHartree model predicted density
# Accelerated computation using gpu4pyscf and density_fit

import sys
import os
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'energy_barrier'))

# gpu4pyscf (CuPy) must be imported before torch
import gpu4pyscf
import cupy as cp
import torch
from pyscf import gto, dft, scf
from pyscf.tools import molden
from gpu4pyscf.dft import numint as gpu_numint
from read_model import load_best_model
from autograd_module import compute_laplacian_batch, compute_density_gradient_batch
from painn import compute_rbf


def build_edge_index_from_coords(x, r_cut):
    """Build atom-atom neighbor graph using cKDTree, consistent with training pipeline (float64, strict < cutoff)"""
    x_np = x.detach().cpu().numpy()
    tree = cKDTree(x_np)
    pairs = np.array(list(tree.query_pairs(r_cut)), dtype=np.int64)  # d < r_cut
    if pairs.size == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    ij = torch.from_numpy(pairs).to(x.device)
    edge_index = torch.cat([ij.t(), ij[:, [1, 0]].t()], dim=1).contiguous()
    return edge_index.long()


def build_grid_edge_index(grid_coords, x, r_cut_grid):
    """Build grid-atom neighbor graph using cKDTree, consistent with training pipeline (float64, d <= cutoff)"""
    x_np = x.detach().cpu().numpy()
    g_np = grid_coords.detach().cpu().numpy()
    tree = cKDTree(x_np)
    neigh = tree.query_ball_point(g_np, r_cut_grid)  # d <= r_cut_grid
    if len(neigh) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    lens = np.fromiter((len(ns) for ns in neigh), dtype=np.int64)
    if lens.sum() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    grid_idx = np.repeat(np.arange(len(neigh), dtype=np.int64), lens)
    node_idx = np.concatenate(neigh).astype(np.int64, copy=False)
    grid_idx = torch.from_numpy(grid_idx).to(x.device)
    node_idx = torch.from_numpy(node_idx).to(x.device)
    return torch.stack([grid_idx, node_idx], dim=0).contiguous()

def generate_grid_points(mol, grid_level=4):
    """Generate grid points around the molecule for density calculation"""
    # Create DFT grid
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    
    return grids.coords, grids.weights

def density_to_dm(mol, coords, weights, hartree_potential,
                  density_values, density_gradient,
                  h_core=None, s_ovlp=None, ni=None, batch_size=100000, xc='pbe'):
    """
    Compute density matrix and total energy from grid density and potential (GGA functional version, GPU accelerated)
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
        
    # === Compute XC energy density and functional derivative using CPU PySCF ===
    # Note: We compute eval_xc on CPU because the network predicted density is already on CPU (Numpy array)
    # And eval_xc takes much less time compared to integration, no need for GPU computation (Libxc is tricky to call on GPU)
    if ni is None:
        ni = dft.numint.NumInt()
        
    rho = np.zeros((4, n_grids))
    rho[0] = density_values
    rho[1] = density_gradient[:, 0]  # ∂ρ/∂x
    rho[2] = density_gradient[:, 1]  # ∂ρ/∂y
    rho[3] = density_gradient[:, 2]  # ∂ρ/∂z

    exc, vxc_tuple = ni.eval_xc(xc, rho, spin=0, deriv=1)[:2]
    v_rho = vxc_tuple[0]
    v_sigma = vxc_tuple[1]

    # === GPU accelerated numerical integration (Build V_eff matrix) ===
    # 1. Prepare weights and correction vectors, and transfer to GPU
    w = weights
    h_and_vrho = (hartree_potential + v_rho) * 0.5  # Multiply by 0.5 because of final symmetrization
    
    # Construct wv matrix: wv[0] is scalar potential correction, wv[1:4] are GGA gradient corrections
    wv = np.empty((4, n_grids))
    wv[0] = w * h_and_vrho
    wv[1] = w * 2.0 * v_sigma * density_gradient[:, 0]
    wv[2] = w * 2.0 * v_sigma * density_gradient[:, 1]
    wv[3] = w * 2.0 * v_sigma * density_gradient[:, 2]

    # Fill NaN/inf with 0 due to extremely small density or inaccurate model prediction on grid
    np.nan_to_num(wv, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # We manually pass grid batches to prevent CuPy OOM
    # 2. Initialize gpu4pyscf NumInt
    gpu_ni = gpu_numint.NumInt()
    
    # eval_ao requires a large output buffer (4, N_grids, N_ao)
    mat_cp = cp.zeros((nao, nao), dtype=cp.float64)
    n_grids = len(coords)
    batch_size = min(n_grids, batch_size)  # Control VRAM peak usage
    
    for i0 in range(0, n_grids, batch_size):
        i1 = min(i0 + batch_size, n_grids)
        coords_batch = cp.asarray(coords[i0:i1])
        wv_batch = cp.asarray(wv[:, i0:i1])
        
        # Get ao of the current batch (4, batch_size, N_ao)
        ao_cp = gpu_ni.eval_ao(mol, coords_batch, deriv=1)
        
        # aow = sum_{i=0}^3 ao_i * wv_i 
        aow_cp = ao_cp * wv_batch[:, :, cp.newaxis]
        aow_sum_cp = cp.sum(aow_cp, axis=0) # (batch_size, N_ao)
        
        # Accumulate to the main matrix
        mat_cp += cp.dot(ao_cp[0].T, aow_sum_cp)
        
        # Clear current batch VRAM
        del coords_batch, wv_batch, ao_cp, aow_cp, aow_sum_cp
        cp.get_default_memory_pool().free_all_blocks()
    
    # Symmetrize
    mat_cp = mat_cp + mat_cp.T
    
    # Transfer integral matrix from GPU to CPU
    mat = mat_cp.get()
    
    # Free GPU VRAM
    del mat_cp
    cp.get_default_memory_pool().free_all_blocks()

    # === Build Fock matrix and diagonalize (CPU) ===
    # Since matrix dimensions (N_ao, N_ao) are small (a few thousands), CPU diagonalization has no bottleneck
    H_final = h_core + mat
    orbital_energies, c_final = scf.hf.eig(H_final, s_ovlp)
    dm_final = 2 * c_final[:,:nocc] @ c_final[:,:nocc].T

    return dm_final, orbital_energies, c_final, exc, v_rho, v_sigma


def compute_dipole(mol, dm):
    """
    Calculate electric dipole moment (Debye) according to density matrix.

    Dipole moment definition (atomic unit, Bohr·e):
        μ_α = -Tr(D · r_α) + Σ_I Z_I · R_{I,α}

    Parameters
    ----
    mol : pyscf.gto.Mole  —— Molecule object
    dm  : ndarray (nao, nao)  —— Density matrix (CPU numpy)

    Returns
    ----
    dipole_debye : ndarray (3,)  —— Dipole moment components (Debye)
    dipole_au   : ndarray (3,)  —— Dipole moment components (atomic units)
    """
    dm_np = dm.get() if hasattr(dm, 'get') else np.asarray(dm, dtype=np.float64)

    # Electronic contribution: -Tr(D · r_α) for α=x,y,z
    # int1e_r shape (3, nao, nao)
    r_ints = mol.intor('int1e_r')          # (3, nao, nao)
    e_contrib = -np.einsum('xij,ji->x', r_ints, dm_np)  # (3,)

    # Nuclear contribution: Σ_I Z_I * R_{I,α}
    atom_coords  = mol.atom_coords()       # (natm, 3) Bohr
    atom_charges = mol.atom_charges()     # (natm,)
    n_contrib = np.einsum('i,ix->x', atom_charges, atom_coords)  # (3,)

    dipole_au    = e_contrib + n_contrib
    DEBYE        = 2.541746              # 1 a.u. = 2.541746 Debye
    dipole_debye = dipole_au * DEBYE
    return dipole_debye, dipole_au


def compute_dipole_from_rho(mol, rho, coords, weights):
    r"""
    Calculate electric dipole moment (Debye) according to grid density.

    Dipole moment definition (atomic unit, Bohr·e):
        μ = - \int rho(r) * r dr + Σ_I Z_I · R_{I}

    Parameters
    ----
    mol     : pyscf.gto.Mole  —— Molecule object
    rho     : ndarray (ngrids,) —— Electron density on grid points (model predicted result)
    coords  : ndarray (ngrids, 3) —— Grid coordinates (Bohr)
    weights : ndarray (ngrids,) —— Integral weights

    Returns
    ----
    dipole_debye : ndarray (3,)  —— Dipole moment components (Debye)
    dipole_au   : ndarray (3,)  —— Dipole moment components (atomic units)
    """
    # 1. Calculate total electrons of current grid density and perform forced normalization
    # Since model predicted density might not strictly equal integer electrons, and large molecules are often not at origin,
    # A tiny normalization error (0.5%) in a non-centrosymmetric coordinate system can cause huge dipole moment deviation.
    n_elec_integrated = np.sum(weights * rho)
    n_elec_target = mol.nelectron
    
    if n_elec_integrated > 1e-6:
        rho_norm = rho * (n_elec_target / n_elec_integrated)
    else:
        rho_norm = rho

    # 2. Electronic contribution: - \int rho_norm(r) * r_α dr
    e_contrib = -np.sum(weights[:, np.newaxis] * rho_norm[:, np.newaxis] * coords, axis=0)

    # 3. Nuclear contribution: Σ_I Z_I * R_{I,α}
    atom_coords  = mol.atom_coords()       # (natm, 3) Bohr
    atom_charges = mol.atom_charges()      # (natm,)
    n_contrib = np.einsum('i,ix->x', atom_charges, atom_coords)  # (3,)

    dipole_au    = e_contrib + n_contrib
    DEBYE        = 2.541746               # 1 a.u. = 2.541746 Debye
    dipole_debye = dipole_au * DEBYE
    return dipole_debye, dipole_au

class NonSCFCalculator:
    """
    DeepHartree Model Non-SCF KS Energy Calculator

    Pipeline:
        1. Model inference → Hartree potential, density, density gradient
        2. density_to_dm → Diagonalized density matrix dm, orbital energy ε_i, orbital coefficients mo_coeff
        3. Use gpu4pyscf for density fitting to quickly compute mf.energy_tot(dm)
    """

    def __init__(self, model_path, device=None, grid_level=5, xc='pbe',
                 model_batch_size=5000, grid_batch_size=100000, r_cut=8.0, r_cut_grid=8.0, verbose=1):
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        self.grid_level = grid_level
        self.xc = xc.lower()
        self.model_batch_size = model_batch_size
        self.grid_batch_size = grid_batch_size
        self.r_cut = r_cut
        self.r_cut_grid = r_cut_grid
        self.verbose = verbose

        energy_barrier_dir = os.path.join(os.path.dirname(__file__), '..', 'energy_barrier')
        original_cwd = os.getcwd()
        os.chdir(energy_barrier_dir)
        # Load base model (3 layers)
        self.model_base = load_best_model(model_path, device=self.device)
        os.chdir(original_cwd)

        self._ni = dft.numint.NumInt()

    def _compute_implicit_charge(self, charges, x, edge_index):
        """
        Compute implicit charge Q = sum(Z_star) + sum(Q_i).
        Z_star comes from atom feature map, Q_i comes from fixed baseline parameters.
        """
        with torch.no_grad():
            z = charges.long()
            s = self.model_base.elem_embedding(z)
            v = x.new_zeros((s.shape[0], s.shape[1], 3))

            src_indices = edge_index[0]
            dst_indices = edge_index[1]
            diff_edges = x[src_indices] - x[dst_indices]
            dist_edges = diff_edges.norm(dim=-1, keepdim=True)
            unit_edges = diff_edges / (dist_edges + 1e-8)
            rbf_edges = compute_rbf(
                dist_edges,
                rbf_dim=self.model_base.rbf_dim,
                r_cut=self.model_base.r_cut,
            )

            for layer in self.model_base.layers:
                ds1, dv1 = layer.message(s, v, edge_index, rbf_edges, dist_edges, unit_edges)
                s = s + ds1
                ds2, dv2 = layer.update(s, v)
                s = s + ds2
                v = v + dv1 + dv2
                s = layer.s_proj(s)
                v = layer.v_proj(v.transpose(1, 2)).transpose(1, 2)

            z_star = self.model_base.charge_net(s)
            learned_charge = float(z_star.sum().item())

        fixed_charge = 0.0
        for zval in z.detach().cpu().tolist():
            param = self.model_base.param.get(zval, self.model_base.param.get(str(zval)))
            if param is None:
                continue
            fixed_charge += float(np.sum(np.asarray(param['Q'], dtype=np.float64)))

        implicit_charge = learned_charge + fixed_charge
        return implicit_charge, learned_charge, fixed_charge

    def _run_model_inference(self, mol):
        """
        Model inference: returns grid_coords, weights, v_H, rho, grad_rho
        """
        atom_charges = np.array(mol.atom_charges())
        atom_coords = np.array(mol.atom_coords())
        grid_coords, weights = generate_grid_points(mol, grid_level=self.grid_level)

        charges = torch.tensor(atom_charges, dtype=torch.float32, device=self.device)
        x = torch.tensor(atom_coords, dtype=torch.float32, device=self.device)

        num_atoms = charges.shape[0]
        h = charges.unsqueeze(1)
        edge_index = build_edge_index_from_coords(x, self.r_cut)
        node_batch = torch.zeros(num_atoms, dtype=torch.long, device=self.device)
        implicit_charge, learned_charge, fixed_charge = self._compute_implicit_charge(
            charges, x, edge_index
        )

        total_grid_points = len(grid_coords)
        hartree_list, density_list, grad_density_list = [], [], []
        num_batches = (total_grid_points + self.model_batch_size - 1) // self.model_batch_size

        for batch_idx in range(num_batches):
            s = batch_idx * self.model_batch_size
            e = min(s + self.model_batch_size, total_grid_points)

            grid_batch_coords = torch.tensor(
                grid_coords[s:e], dtype=torch.float32,
                device=self.device, requires_grad=True
            )
            grid_edge_index = build_grid_edge_index(grid_batch_coords, x, self.r_cut_grid)
            grid_batch_idx = torch.zeros(grid_batch_coords.shape[0], dtype=torch.long, device=self.device)

            batch = {
                'x': x, 'h': h, 'grid_coords': grid_batch_coords,
                'edge_index': edge_index, 'grid_edge_index': grid_edge_index,
                'node_batch': node_batch, 'grid_batch': grid_batch_idx
            }
            # Final potential = Base model output
            output = self.model_base(
                batch['h'], batch['x'], batch['edge_index'],
                batch['grid_coords'], batch['grid_edge_index'],
                batch['node_batch'], batch['grid_batch']
            ).squeeze(-1)

            laplacian = compute_laplacian_batch(output, batch, is_training=True)
            density = laplacian / (-4 * torch.pi)

            grad_laplacian = compute_density_gradient_batch(laplacian, batch)
            density_grad = grad_laplacian / (-4 * torch.pi)

            hartree_list.append(output.detach().cpu().numpy())
            density_list.append(density.detach().cpu().numpy())
            grad_density_list.append(density_grad.detach().cpu().numpy())

            del grid_batch_coords, grid_edge_index, grid_batch_idx, batch
            del output, laplacian, density, grad_laplacian, density_grad
            torch.cuda.empty_cache()

        del h, edge_index, node_batch
        torch.cuda.empty_cache()

        return (grid_coords, weights,
                np.concatenate(hartree_list),
                np.concatenate(density_list),
                np.concatenate(grad_density_list),
                implicit_charge,
                learned_charge,
                fixed_charge)

    def compute_energy(self, mol):
        """
        Compute Non-SCF KS energy
        """
        (
            grid_coords, weights, v_H, rho_model, grad_rho_model,
            implicit_charge, learned_charge, fixed_charge
        ) = self._run_model_inference(mol)

        h_core = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
        s_ovlp = mol.intor('int1e_ovlp')

        # Note: dm, mo_energy, mo_coeff etc returned here are numpy arrays on CPU
        dm, mo_energy, mo_coeff, exc, v_rho, v_sigma = density_to_dm(
            mol, grid_coords, weights, v_H, rho_model, grad_rho_model,
            h_core=h_core, s_ovlp=s_ovlp, ni=self._ni, batch_size=self.grid_batch_size, xc=self.xc
        )

        # 1. Direct energy component computation from model predicted rho and v_H (Grid-based)
        e_hartree_model_grid = 0.5 * np.sum(weights * rho_model * v_H)
        e_xc_model_grid = np.sum(weights * rho_model * exc)
        n_elec_model = np.sum(weights * rho_model)
        density_charge_diff = float(mol.nelectron - n_elec_model)
        implicit_charge_diff = float(mol.nelectron - implicit_charge)

        # 2. Compute Harris energy
        sigma_model = np.sum(grad_rho_model**2, axis=1)
        e_v_xc_model = np.sum(weights * (rho_model * v_rho + 2.0 * sigma_model * v_sigma))
        sum_eps = np.sum(mo_energy[:mol.nelectron // 2]) * 2.0
        e_harris = sum_eps - e_hartree_model_grid - e_v_xc_model + e_xc_model_grid + mol.energy_nuc()

        # print(f"[Charge] N_ele = {mol.nelectron:.6f}")
        # print(
        #     f"[Charge] Integral[rho dr] = {n_elec_model:.6f}, "
        #     f"N_ele - Integral[rho dr] = {density_charge_diff:.6e}\n"
        #     f"N_ele - Integral[rho dr]/N = {density_charge_diff/mol.nelectron:.6e}"
        # )
        # print(
        #     f"[Charge] Implicit Q = {implicit_charge:.6f} "
        #     f"(sum Z_star = {learned_charge:.6f}, sum Q_i = {fixed_charge:.6f}), "
        #     f"N_ele - Q = {implicit_charge_diff:.6e}\n"
        #     f"N_ele - Q/N = {implicit_charge_diff/mol.nelectron:.6e}"
        # )

        # Compute standard energy components using PySCF based on model-generated dm
        mf = dft.RKS(mol).density_fit() #.to_gpu()
        mf.xc = self.xc
        mf.grids.level = self.grid_level
        mf.max_cycle = 0
        mf.verbose = self.verbose
        
        # Even with max_cycle=0, kernel checks for convergence and outputs warnings.
        # We turn off the check here to avoid "SCF not converged" prints.
        mf.check_convergence = False
        dm_np = dm.astype(np.float64)
        e_tot = mf.kernel(dm0=dm_np)

        # # Save non-SCF mf as molden file
        # mf_cpu = mf.to_cpu()
        # from collections import Counter
        # _counts = Counter(mol.atom_pure_symbol(i) for i in range(mol.natm))
        # _formula = ''.join(f'{e}{c}' if c > 1 else e for e, c in sorted(_counts.items()))
        # molden_file = f'{_formula}_nonscf.molden'
        # molden.from_mo(mol, molden_file, mf_cpu.mo_coeff, occ=mf_cpu.mo_occ, ene=mf_cpu.mo_energy)
        # print(f"[Molden] Non-SCF mf saved to {molden_file}")
        # del mf_cpu


        # Robust extraction of each energy component
        # e_nuc_nuc is nucleus-nucleus repulsion energy
        e_nuc_nuc = float(mf.energy_nuc())
        
        # Compute kinetic and nuclear attraction energy (via dm)
        dm_np = dm.astype(np.float64)
        t_matrix = mol.intor('int1e_kin')
        v_nuc_matrix = mol.intor('int1e_nuc')
        e_kin = float(np.sum(dm_np * t_matrix))
        e_nuc = float(np.sum(dm_np * v_nuc_matrix))

        # Extract Coulomb (J) and XC energies from scf_summary (PySCF standard method)
        e_coul = float(mf.scf_summary.get('coul', 0))
        e_xc = float(mf.scf_summary.get('xc', 0))

        results = {
            'e_tot': float(e_tot),
            'e_harris': float(e_harris),
            'e_kin': e_kin,
            'e_nuc': e_nuc,
            'e_coul': e_coul,
            'e_xc': e_xc,
            'e_nuc_nuc': e_nuc_nuc,
            'e_hartree_model_grid': float(e_hartree_model_grid),
            'e_xc_model_grid': float(e_xc_model_grid),
            'n_elec_model': float(n_elec_model),
            'implicit_charge': float(implicit_charge),
            'implicit_learned_charge': float(learned_charge),
            'implicit_fixed_charge': float(fixed_charge),
            'density_charge_diff': density_charge_diff,
            'implicit_charge_diff': implicit_charge_diff,
            'mf': mf,
            'rho_model': rho_model,
            'weights': weights,
            'grid_coords': grid_coords,
            'dm': dm_np,
            'dm_np': dm_np,   # CPU numpy density matrix, for dipole moment computation
            'mo_energy': mo_energy,
            'mo_coeff': mo_coeff,
        }


        return results
