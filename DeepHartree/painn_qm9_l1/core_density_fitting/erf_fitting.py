import json
import argparse
import math
import os

import numpy as np
import torch


ELEMENT_SPINS = {
    "H": 1,
    "C": 2,
    "N": 3,
    "O": 2,
    "F": 1,
}

ELEMENT_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}

# Number of fixed Gaussian components for isolated-atom density fitting.
# This mirrors the VQM24 convention for the QM9 element subset.
ELEMENT_N_COMP = {
    "H": 4,
    "C": 12,
    "N": 12,
    "O": 12,
    "F": 12,
}

def spherically_average_density(coords, rho, weights):
    """Spherically averages the electron density across radial shells."""
    r = np.linalg.norm(coords, axis=-1)
    r_rounded = np.round(r, decimals=6)
    unique_r, inverse_indices = np.unique(r_rounded, return_inverse=True)
    
    rho_averaged = np.zeros_like(rho)
    for i in range(len(unique_r)):
        mask = (inverse_indices == i)
        w_shell = weights[mask]
        rho_shell = rho[mask]
        
        sum_w = w_shell.sum()
        if sum_w > 1e-12:
            avg_val = np.sum(w_shell * rho_shell) / sum_w
        else:
            avg_val = rho_shell.mean()
        rho_averaged[mask] = avg_val
    return rho_averaged

def calculate_atom_density(symbol, spin, basis="def2-svp", xc="PBE", grid_level=3):
    """Calculates spherical isolated atom density with PySCF PBE/def2-SVP."""
    from pyscf import gto, dft
    mol = gto.M(
        atom=f"{symbol} 0 0 0",
        basis=basis,
        spin=spin,
        charge=0,
    )
    mf = dft.UKS(mol)
    mf.xc = xc
    mf.grids.level = grid_level
    mf.kernel()
    
    coords = mf.grids.coords
    weights = mf.grids.weights
    
    dm = mf.make_rdm1()
    if isinstance(dm, tuple) or (isinstance(dm, np.ndarray) and dm.ndim == 3):
        dm_tot = dm[0] + dm[1]
    else:
        dm_tot = dm
    
    ao = mf._numint.eval_ao(mol, coords)
    rho = mf._numint.eval_rho(mol, ao, dm_tot)
    rho_spherical = spherically_average_density(coords, rho, weights)
    return coords, rho_spherical, weights

def gaussian_mixture_density_torch(r, Q, sigma):
    r2 = r ** 2
    denom = (torch.pi ** 1.5) * (sigma ** 3)
    exps = torch.exp(-r2.unsqueeze(1) / (sigma.unsqueeze(0) ** 2))
    terms = (Q / denom).unsqueeze(0) * exps
    return terms.sum(dim=1)

def normalized_charges(logits, target_charge):
    return torch.softmax(logits, dim=0) * float(target_charge)

def finalize_charges(charges, target_charge):
    charges = np.asarray(charges, dtype=np.float64)
    charges *= float(target_charge) / math.fsum(charges.tolist())
    charges[-1] += float(target_charge) - math.fsum(charges.tolist())
    if abs(math.fsum(charges.tolist()) - float(target_charge)) > 1e-12:
        raise RuntimeError("Failed to enforce Gaussian charge conservation")
    return charges

def fit_gaussian_density(coords, rho, weights, n_comp, target_charge):
    """Fits an isotropic Gaussian mixture to target density using grid weights in loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-8
    coords_t = torch.from_numpy(coords).float().to(device)
    rho_t = torch.from_numpy(rho.astype(np.float32)).to(device)
    weights_t = torch.from_numpy(weights.astype(np.float32)).to(device)
    
    r = torch.norm(coords_t, dim=-1)
    
    # Integrated electron count
    electron_count = float(np.sum(rho * weights))
    print(f"Integrated electron count: {electron_count:.6f}")
    print(f"Enforcing Gaussian charge: sum(Q)={target_charge}")
    
    # Initialize parameters
    Q0 = np.full(n_comp, target_charge / n_comp, dtype=np.float32)
    sigma0 = np.linspace(0.1, 4.0, n_comp, dtype=np.float32)
    
    a = torch.nn.Parameter(torch.log(torch.from_numpy(Q0 + eps).to(device)))
    b = torch.nn.Parameter(torch.log(torch.from_numpy(sigma0 + eps).to(device)))
    
    # 1. Adam Stage (Initial global step)
    print("Running Adam optimization stage...")
    adam = torch.optim.Adam([a, b], lr=0.1)
    for step in range(1500):
        adam.zero_grad()
        Q = normalized_charges(a, target_charge)
        s = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, s)
        loss = (((pred - rho_t) ** 2) * weights_t).sum() / (weights_t.sum() + eps)
        loss.backward()
        adam.step()
        if (step + 1) % 500 == 0:
            print(f"  Adam Step {step+1}, Weighted L2 Loss: {loss.item():.6e}")
            
    # 2. LBFGS Stage (Fine refinement)
    print("Running LBFGS optimization stage...")
    lbfgs = torch.optim.LBFGS([a, b], lr=0.5, max_iter=2000, history_size=15, line_search_fn='strong_wolfe')
    count = {'i': 0}
    def closure():
        lbfgs.zero_grad()
        Q = normalized_charges(a, target_charge)
        s = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, s)
        loss = (((pred - rho_t) ** 2) * weights_t).sum() / (weights_t.sum() + eps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a, b], max_norm=1.0)
        count['i'] += 1
        if count['i'] % 100 == 0:
            print(f"  LBFGS Iteration {count['i']}, Weighted L2 Loss: {loss.item():.6e}")
        return loss
    lbfgs.step(closure)
    
    Q_opt = normalized_charges(a, target_charge).detach().cpu().numpy()
    Q_opt = finalize_charges(Q_opt, target_charge)
    sigma_opt = torch.exp(b).detach().cpu().numpy()
    print(f"Final Gaussian charge: sum(Q)={math.fsum(Q_opt.tolist()):.12f}")
    return Q_opt, sigma_opt

def main():
    parser = argparse.ArgumentParser(description="Fit isolated-atom Gaussian core density parameters for QM9 elements.")
    parser.add_argument("--elements", nargs="*", default=list(ELEMENT_SPINS), help="Element symbols to fit.")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--grid-level", type=int, default=3)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    for symbol in args.elements:
        if symbol not in ELEMENT_SPINS:
            raise ValueError(f"Unsupported element {symbol}; known elements: {sorted(ELEMENT_SPINS)}")
        spin = ELEMENT_SPINS[symbol]
        n_comp = ELEMENT_N_COMP[symbol]
        print(f"\n========================================")
        print(f"Fitting Gaussian Density for isolated {symbol} atom (spin={spin})")
        print(f"Using {n_comp} Gaussian components for {symbol}")
        print(f"========================================")
        
        coords, rho, weights = calculate_atom_density(
            symbol,
            spin,
            basis=args.basis,
            xc=args.xc,
            grid_level=args.grid_level,
        )
        Q, sigma = fit_gaussian_density(
            coords,
            rho,
            weights,
            n_comp=n_comp,
            target_charge=ELEMENT_ATOMIC_NUMBERS[symbol],
        )
        
        params = {"Q": Q.tolist(), "sigma": sigma.tolist()}
        filename = os.path.join(script_dir, f"gaussian_params_{symbol}.json")
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=4)
        print(f"Saved optimized parameters to {filename}")


if __name__ == "__main__":
    main()
