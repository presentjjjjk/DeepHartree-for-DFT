import numpy as np
import matplotlib.pyplot as plt
import torch

def parse_cub_file(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    line_idx = 2
    parts = lines[line_idx].split()
    n_atoms = int(parts[0])
    origin = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    line_idx += 1
    grid_info = []
    for i in range(3):
        parts = lines[line_idx].split()
        n_points = int(parts[0])
        vector = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        grid_info.append((n_points, vector))
        line_idx += 1
    atom_charges = []
    atom_coords = []
    for i in range(n_atoms):
        parts = lines[line_idx].split()
        atomic_number = int(parts[0])
        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        atom_charges.append(atomic_number)
        atom_coords.append([x, y, z])
        line_idx += 1
    atom_charges = np.array(atom_charges)
    atom_coords = np.array(atom_coords)
    nx, vx = grid_info[0]
    ny, vy = grid_info[1]
    nz, vz = grid_info[2]
    i_indices, j_indices, k_indices = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'
    )
    grid_coords = (
        origin[np.newaxis, :] +
        i_indices.flatten()[:, np.newaxis] * vx[np.newaxis, :] +
        j_indices.flatten()[:, np.newaxis] * vy[np.newaxis, :] +
        k_indices.flatten()[:, np.newaxis] * vz[np.newaxis, :]
    )
    density_text = ''.join(lines[line_idx:])
    density_grid = np.fromstring(density_text, sep=' ')
    return atom_charges, atom_coords, grid_coords, density_grid

def gaussian_mixture_density(r, Q, sigma):
    '''
    r : [num_grids]
    Q : [num_comp]
    sigma : [num_comp]
    '''
    r2 = r ** 2
    denom = (np.pi ** 1.5) * (sigma ** 3)
    exps = np.exp(-r2[:, None] / (sigma[None, :] ** 2)) # [num_grids,1]/[1,num_comp] = [num_grids,num_comp]
    terms = (Q / denom)[None, :] * exps # [num_comp,1]/[num_grids,num_comp] = [num_grids,num_comp]
    return terms.sum(axis=1) # [num_grids]

def gaussian_mixture_density_torch(r, Q, sigma):
    r2 = r ** 2
    denom = (torch.pi ** 1.5) * (sigma ** 3)
    exps = torch.exp(-r2.unsqueeze(1) / (sigma.unsqueeze(0) ** 2))
    terms = (Q / denom).unsqueeze(0) * exps
    return terms.sum(dim=1)

def fit_gaussian_density(coords, rho, atom_charges, n_comp=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-8
    coords_t = torch.from_numpy(coords).float().to(device)
    rho_t = torch.from_numpy(rho.astype(np.float32)).to(device)
    r = torch.norm(coords_t, dim=-1)
    weights = rho_t * torch.exp(-r**2 / (2 * (0.5 ** 2)))
    weights = weights / (weights.sum() + eps)
    Z = float(atom_charges.sum())
    Q0 = np.full(n_comp, Z / n_comp, dtype=np.float32)
    sigma0 = np.linspace(0.5, 2.0, n_comp, dtype=np.float32)
    a = torch.nn.Parameter(torch.log(torch.from_numpy(Q0 + eps).to(device)))
    b = torch.nn.Parameter(torch.log(torch.from_numpy(sigma0 + eps).to(device)))
    adam = torch.optim.Adam([a, b], lr=0.1)
    for step in range(5000):
        adam.zero_grad()
        Q = torch.exp(a)
        s = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, s)
        loss = (((pred - rho_t) ** 2) * weights).sum() / (weights.sum() + eps)
        loss.backward()
        adam.step()
        print(f"Adam {step+1}, Loss: {loss.item():.6e}")
    lbfgs = torch.optim.LBFGS([a, b], lr=1.0, max_iter=1000, history_size=10, line_search_fn='strong_wolfe')
    count = {'i': 0}
    def closure():
        lbfgs.zero_grad()
        Q = torch.exp(a)
        s = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, s)
        loss = (((pred - rho_t) ** 2) * weights).sum() / (weights.sum() + eps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a, b], max_norm=1.0)
        count['i'] += 1
        print(f"LBFGS {count['i']}, Loss: {loss.item():.6e}")
        return loss
    lbfgs.step(closure)
    Q_opt = torch.exp(a).detach().cpu().numpy()
    sigma_opt = torch.exp(b).detach().cpu().numpy()
    return Q_opt, sigma_opt, r.detach().cpu().numpy(), rho_t.detach().cpu().numpy()

def plot_density(r, rho, Q, sigma):
    pred = gaussian_mixture_density(r, Q, sigma)
    plt.scatter(r, pred, label="Predicted", c="r", s=1)
    plt.scatter(r, rho, label="True", c="b", s=1)
    plt.xlabel("Distance (Bohr)")
    plt.ylabel("Density")
    plt.title("True vs Predicted Density")
    plt.savefig("true_pred_density_F.png")

if __name__ == "__main__":
    import json
    atom_charges, _, coords, rho = parse_cub_file('F.cub')
    Q, sigma, r, rho = fit_gaussian_density(coords, rho, atom_charges, n_comp=10)
    plot_density(r, rho, Q, sigma)
    params = {"Q": Q.tolist(), "sigma": sigma.tolist()}
    with open("gaussian_params_F.json", "w") as f:
        json.dump(params, f, indent=4)