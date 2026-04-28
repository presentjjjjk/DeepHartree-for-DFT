
from pyscf import gto, dft,lib
import time
import numpy as np
from generate_grids import generate_grid_points, density_to_dm
from read_model import load_best_model
import torch
from utils import build_edge_index_from_coords, build_grid_edge_index
from autograd_module import compute_laplacian_batch, compute_density_gradient_batch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Reuse geometry construction functions from generate_pe_orca_input.py ---
from generate_pe_orca_input import (
    build_polyethylene_backbone,
    add_hydrogens,
)

lib.num_threads(32)


def build_pyscf_mol(repeat_units: int, basis: str = 'def2-tzvp') -> gto.Mole:
    """Build PySCF Mole object from generate_pe_orca_input geometry."""
    backbone = build_polyethylene_backbone(repeat_units)
    atoms = add_hydrogens(backbone)          # list[(element, Vec3)]

    # PySCF atom string format: "El x y z; ..."
    atom_str = "; ".join(
        f"{el} {v.x:.8f} {v.y:.8f} {v.z:.8f}"
        for el, v in atoms
    )
    mol = gto.M(
        atom=atom_str,
        basis=basis,
        charge=0,
        spin=0,
        verbose=0,          # Silent mode
    )
    return mol


def calculate_hartree_and_density(
    model, molecule, device,
    input_channels=32, batch_size=5000,
    r_cut=8.0, r_cut_grid=8.0,
    node_chunk_size=40,
    calc_gradient=False
):
    # Write node_chunk_size to model, forward() reads it via getattr
    model.node_chunk_size = node_chunk_size

    charges = torch.tensor(molecule['charges'], dtype=torch.float32, device=device)
    x = torch.tensor(molecule['coords'],  dtype=torch.float32, device=device)

    num_atoms = charges.shape[0]
    h_0e = charges.unsqueeze(1)
    h_0o = torch.zeros(num_atoms, input_channels, dtype=torch.float32, device=device)
    h_high = []
    for l in range(1, 5):
        h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)),
                                  dtype=torch.float32, device=device))
        h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)),
                                  dtype=torch.float32, device=device))
    h = torch.cat([h_0e, h_0o] + h_high, dim=-1)

    edge_index = build_edge_index_from_coords(x, r_cut)
    node_batch = torch.zeros(num_atoms, dtype=torch.long, device=device)

    grid_coords_np = molecule['grid_coords']
    total_grid_points = len(grid_coords_np)
    hartree_potentials = []
    densities = []
    density_gradients = []
    num_batches = (total_grid_points + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, total_grid_points)

        grid_coords_batch = torch.tensor(
            grid_coords_np[start_idx:end_idx],
            dtype=torch.float32, device=device, requires_grad=True
        )
        grid_edge_index = build_grid_edge_index(grid_coords_batch, x, r_cut_grid)
        grid_batch = torch.zeros(grid_coords_batch.shape[0], dtype=torch.long, device=device)

        batch = {
            'x': x, 'h': h, 'grid_coords': grid_coords_batch,
            'edge_index': edge_index, 'grid_edge_index': grid_edge_index,
            'node_batch': node_batch, 'grid_batch': grid_batch
        }

        output = model(
            batch['h'], batch['x'], batch['edge_index'],
            batch['grid_coords'], batch['grid_edge_index'],
            batch['node_batch'], batch['grid_batch']
        ).squeeze(-1)

        # Compute Laplacian. Only retain computation graph when density gradient is needed (calc_gradient=True)
        laplacian = compute_laplacian_batch(output, batch, is_training=calc_gradient)
        density = laplacian / (-4 * torch.pi)

        hartree_potentials.append(output.detach().cpu().numpy())
        densities.append(density.detach().cpu().numpy())

        if calc_gradient:
            # Compute density gradient (3rd-order derivative of potential). No need to retain graph afterwards
            grad_laplacian = compute_density_gradient_batch(laplacian, batch, is_training=False)
            density_grad = grad_laplacian / (-4 * torch.pi)
            density_gradients.append(density_grad.detach().cpu().numpy())

    if calc_gradient:
        return (
            np.concatenate(hartree_potentials, axis=0),
            np.concatenate(densities, axis=0),
            np.concatenate(density_gradients, axis=0),
        )
    else:
        return (
            np.concatenate(hartree_potentials, axis=0),
            np.concatenate(densities, axis=0),
        )


def benchmark_single(repeat_units: int, model, device, run_dft: bool = True) -> dict:
    """Benchmark DeepHartree and DFT for polyethylene with given repeat units.
    Set run_dft=False to skip DFT/DF-DFT (corresponding fields will be None).
    """
    print(f"\n{'='*60}")
    print(f"  Repeat units = {repeat_units}")
    print(f"{'='*60}")

    mol = build_pyscf_mol(repeat_units)
    grid_coords, weights = generate_grid_points(mol, grid_level=5)

    atom_charges = np.array(mol.atom_charges())
    atom_coords  = np.array(mol.atom_coords())

    molecule = {
        'charges':     atom_charges,
        'coords':      atom_coords,
        'grid_coords': grid_coords,
    }

    # -- DeepHartree model timing --
    t0 = time.time()
    calculate_hartree_and_density(model, molecule, device, calc_gradient=False)
    model_time = time.time() - t0
    
    t0_full = time.time()
    hp, dv, dg = calculate_hartree_and_density(model, molecule, device, calc_gradient=True)
    dm, _, _, _ = density_to_dm(mol, grid_coords, weights, hp, dv, dg)
    model_full_time = time.time() - t0_full
    
    print(f"  [DeepHartree (NN) ] time = {model_time:.2f} s")
    print(f"  [DeepHartree (Full)] time = {model_full_time:.2f} s")

    dft_time    = None
    df_dft_time = None

    if run_dft:
        # -- PySCF DFT timing (no density fitting) --
        t0 = time.time()
        mf = dft.RKS(mol)
        mf.grids.level = 5  # <--- CRITICAL: Force same ultra-dense grid
        mf.xc = 'pbe'
        mf.verbose = 0
        mf.kernel()
        dft_time = time.time() - t0
        print(f"  [PySCF DFT   ] time = {dft_time:.2f} s")

        # -- PySCF DF-DFT timing (density fitting acceleration) --
        t0 = time.time()
        mf_df = dft.RKS(mol).density_fit()
        mf_df.grids.level = 5  # <--- CRITICAL: Force same ultra-dense grid
        mf_df.xc = 'pbe'
        mf_df.verbose = 0
        mf_df.kernel()
        df_dft_time = time.time() - t0
        print(f"  [PySCF DF-DFT] time = {df_dft_time:.2f} s")
    else:
        print(f"  [PySCF DFT   ] skipped")
        print(f"  [PySCF DF-DFT] skipped")

    return {
        'repeat_units': repeat_units,
        'model_time':   model_time,
        'model_full_time': model_full_time,
        'dft_time':     dft_time,
        'df_dft_time':  df_dft_time,
    }


def plot_timing(results: list[dict], save_path: str = 'timing_comparison.png') -> None:
    """Plot time complexity comparison curves and save. DFT/DF-DFT only plotted for data points (non-None)."""
    ns    = [r['repeat_units'] for r in results]
    t_mod = [r['model_time']   for r in results]
    t_mod_full = [r['model_full_time'] for r in results]

    # Filter None: only keep points with DFT data
    dft_pairs    = [(r['repeat_units'], r['dft_time'])    for r in results if r['dft_time']    is not None]
    df_dft_pairs = [(r['repeat_units'], r['df_dft_time']) for r in results if r['df_dft_time'] is not None]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(ns, t_mod, marker='o', linewidth=2, color='steelblue',
            label='DeepHartree (NN only)')
    ax.plot(ns, t_mod_full, marker='d', linewidth=2, color='mediumpurple',
            label='DeepHartree (NN + Density Grad + SCF iter 0)')

    if dft_pairs:
        ns_dft, t_dft = zip(*dft_pairs)
        ax.plot(ns_dft, t_dft, marker='s', linewidth=2, color='tomato',
                label='PySCF DFT (PBE/def2-TZVP)')

    if df_dft_pairs:
        ns_df, t_df = zip(*df_dft_pairs)
        ax.plot(ns_df, t_df, marker='^', linewidth=2, color='darkorange', linestyle='--',
                label='PySCF DF-DFT (PBE/def2-TZVP, density fitting)')

    ax.set_xlabel('Number of repeat units (PE)', fontsize=13)
    ax.set_ylabel('Wall-clock time (s)',          fontsize=13)
    ax.set_title('Time Complexity: DeepHartree vs DFT vs DF-DFT', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_xticks(ns)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to: {save_path}")


# --- Config: modify here to change test polymer sizes ---──
REPEAT_UNITS_LIST = [2, 4, 6, 10, 14, 20, 30 ,50] 
OUTPUT_FIGURE     = 'timing_comparison.png'
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = load_best_model('best_model.pth', device=device)

    DFT_LIMIT = 8  

    results = []
    for i, n in enumerate(REPEAT_UNITS_LIST):
        result = benchmark_single(n, model, device, run_dft=(i < DFT_LIMIT))
        results.append(result)

    # Print summary table
    print("\n\n" + "─"*78)
    print(f"{'Repeat Units':>12} | {'DeepHartree (NN)':>16} | {'DeepHartree (Full)':>18} | {'DFT (s)':>10} | {'DF-DFT (s)':>11}")
    print("─"*12 + "-+-" + "─"*16 + "-+-" + "─"*18 + "-+-" + "─"*10 + "-+-" + "─"*11)
    for r in results:
        dft_str    = f"{r['dft_time']:>10.2f}"    if r['dft_time']    is not None else f"{'—':>10}"
        df_dft_str = f"{r['df_dft_time']:>11.2f}" if r['df_dft_time'] is not None else f"{'—':>11}"
        print(f"{r['repeat_units']:>12} | {r['model_time']:>16.2f} | {r['model_full_time']:>18.2f} | {dft_str} | {df_dft_str}")

    plot_timing(results, save_path=OUTPUT_FIGURE)