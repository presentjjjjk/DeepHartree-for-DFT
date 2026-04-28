# In this file, complete the full process of reconstructing the Hamiltonian matrix

from pyscf import gto, dft, lib
import numpy as np
from generate_grids import generate_grid_points, density_to_dm
from read_model import load_best_model
import torch
from utils import build_edge_index, build_grid_edge_index
from autograd_module import compute_laplacian_batch, compute_density_gradient_batch

lib.num_threads(32)

# Step 1, get the molecule
def create_molecule():
    mol = gto.M(
    atom='''
     C                  0.69834700   -1.25838900   -0.31163900
 C                  1.48118600   -0.03786000    0.18597000
 C                  0.76180500    1.28365400   -0.12259100
 C                 -0.75748100    1.28703900    0.12225400
 C                 -1.48147900   -0.03249000   -0.18573100
 C                 -0.70285700   -1.25597100    0.31135600
 H                  1.22094200    2.09294700    0.48634000
 H                  1.64477200   -0.12751100    1.27785400
 H                  2.48787500   -0.02266000   -0.27354700
 H                  0.62305300   -1.23924400   -1.41547800
 H                  1.23587500   -2.18877300   -0.05496600
 H                 -0.94999000    1.55960300    1.17975900
 H                 -1.20900000    2.09122900   -0.48827300
 H                 -2.48801500   -0.01376300    0.27414000
 H                 -1.64586800   -0.12146900   -1.27755900
 H                 -0.62747200   -1.23752400    1.41519600
 H                 -1.24371800   -2.18432400    0.05433100
 H                  0.95724200    1.55838000   -1.17325400
    ''',
    basis='def2-tzvp',
    charge=0,
    spin=0
    )    
    return mol

def calculate_hartree_and_density(model, molecule, device, input_channels=32, batch_size=10000, r_cut=8.0, r_cut_grid=8.0):
    """
    Compute Hartree potential, electron density, and density gradient.

    Based on the Poisson equation:
        ρ(r) = -∇²v_H(r) / (4π)
        ∇ρ(r) = -∇(∇²v_H(r)) / (4π)
    """
    charges = torch.tensor(molecule['charges'], dtype=torch.float32, device=device)
    x = torch.tensor(molecule['coords'], dtype=torch.float32, device=device)

    num_atoms = charges.shape[0]
    h_0e = charges.unsqueeze(1)
    h_0o = torch.zeros(num_atoms, input_channels, dtype=torch.float32, device=device)
    h_high = []
    for l in range(1,5):
        h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))
        h_high.append(torch.zeros(num_atoms, (2*l+1) * (input_channels//(2*l+1)), dtype=torch.float32, device=device))

    h = torch.cat([h_0e, h_0o] + h_high, dim=-1)

    edge_index = build_edge_index(x, r_cut)
    node_batch = torch.zeros(num_atoms, dtype=torch.long, device=device)

    grid_coords_np = molecule['grid_coords']
    total_grid_points = len(grid_coords_np)
    print(f"Total grid points: {total_grid_points}")
    hartree_potentials = []
    densities = []
    density_gradients = []
    num_batches = (total_grid_points + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, total_grid_points)

        # requires_grad=True for gradient calculation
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
        )
        output = output.squeeze(-1)

        # Density: ρ = -∇²v_H / (4π)
        laplacian = compute_laplacian_batch(output, batch, is_training=True)
        density = laplacian / (-4 * torch.pi)

        # Density gradient: ∇ρ = -∇(∇²v_H) / (4π)
        grad_laplacian = compute_density_gradient_batch(laplacian, batch)
        density_grad = grad_laplacian / (-4 * torch.pi)

        print(f"Batch {batch_idx}/{num_batches} processed.")

        hartree_potentials.append(output.detach().cpu().numpy())
        densities.append(density.detach().cpu().numpy())
        density_gradients.append(density_grad.detach().cpu().numpy())

    return (np.concatenate(hartree_potentials, axis=0),
            np.concatenate(densities, axis=0),
            np.concatenate(density_gradients, axis=0))


def calculate_energy_from_dm(mol, dm, mf_template):
    """
    Compute total energy from density matrix (no SCF iteration).
    """
    vhf = mf_template.get_veff(mol, dm)
    h1e = mf_template.get_hcore(mol)
    e1 = np.einsum('ij,ji->', h1e, dm)
    e_nuc = mol.energy_nuc()
    energy = e1 + vhf.ecoul + vhf.exc + e_nuc
    return energy


def compare_energy(mol, dm_model):
    """
    Compare model-predicted energy with converged DFT energy.
    """
    # Create template mf object
    mf_template = dft.RKS(mol)
    mf_template.xc = 'pbe'
    mf_template.grids.level = 5
    mf_template.grids.build()

    # Compute DFT converged reference
    print("Computing DFT converged reference...")
    mf_ref = dft.RKS(mol)
    mf_ref.xc = 'pbe'
    mf_ref.verbose = 4
    mf_ref.kernel()
    dft_energy = mf_ref.e_tot
    print(f"DFT converged energy: {dft_energy:.10f} Hartree")

    # Compute model-predicted energy (no SCF iteration)
    print("\nComputing model-predicted energy (no SCF)...")
    model_energy = calculate_energy_from_dm(mol, dm_model, mf_template)
    print(f"Model-predicted energy: {model_energy:.10f} Hartree")

    # Print comparison results
    diff = model_energy - dft_energy
    print("\n" + "=" * 60)
    print("Energy Comparison Results:")
    print("=" * 60)
    print(f"{'Method':<20} {'Energy (Hartree)':>20}")
    print("-" * 60)
    print(f"{'DFT (converged)':<20} {dft_energy:>20.10f}")
    print(f"{'Model (no SCF)':<20} {model_energy:>20.10f}")
    print("-" * 60)
    print(f"{'Diff (Model-DFT)':<20} {diff:>20.6e}")
    print("=" * 60)

    # Save results
    with open('energy_comparison.txt', 'w', encoding='utf-8') as f:
        f.write("Energy Comparison Results\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Method':<20} {'Energy (Hartree)':>20}\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'DFT (converged)':<20} {dft_energy:>20.10f}\n")
        f.write(f"{'Model (no SCF)':<20} {model_energy:>20.10f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Diff (Model-DFT)':<20} {diff:>20.6e}\n")
        f.write("=" * 60 + "\n")
    print("Results saved to: energy_comparison.txt")

    return dft_energy, model_energy


if __name__ == "__main__":
    mol = create_molecule()

    grid_coords, weights = generate_grid_points(mol, grid_level=5)

    # Get Hartree potential, density values and density gradient values
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = load_best_model('best_model.pth', device=device)
    atom_charges = np.array(mol.atom_charges())
    atom_coords = np.array(mol.atom_coords())

    molecule = {
        'charges': atom_charges,
        'coords': atom_coords,
        'grid_coords': grid_coords
    }

    hartree_potential, density_values, density_gradient = calculate_hartree_and_density(model, molecule, device)

    # Reconstruct density matrix from predicted density
    dm, _, _, _ = density_to_dm(mol, grid_coords, weights, hartree_potential, density_values, density_gradient)

    # Compare model vs DFT energy
    dft_energy, model_energy = compare_energy(mol, dm)