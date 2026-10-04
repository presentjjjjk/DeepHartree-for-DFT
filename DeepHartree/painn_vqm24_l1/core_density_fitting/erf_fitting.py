import argparse
import json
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
    "Si": 2,
    "P": 3,
    "S": 2,
    "Cl": 1,
    "Br": 1,
}

ELEMENT_ATOMIC_NUMBERS = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
}

# Number of Gaussian components for core density fitting per element
ELEMENT_N_COMP = {
    "H": 4,
    "C": 12,
    "N": 12,
    "O": 12,
    "F": 12,
    "Si": 16,
    "P": 16,
    "S": 16,
    "Cl": 16,
    "Br": 24,
}


def spherically_average_density(coords, rho, weights):
    r = np.linalg.norm(coords, axis=-1)
    r_rounded = np.round(r, decimals=6)
    unique_r, inverse_indices = np.unique(r_rounded, return_inverse=True)

    rho_averaged = np.zeros_like(rho)
    for i in range(len(unique_r)):
        mask = inverse_indices == i
        w_shell = weights[mask]
        rho_shell = rho[mask]
        sum_w = w_shell.sum()
        if sum_w > 1e-12:
            rho_averaged[mask] = np.sum(w_shell * rho_shell) / sum_w
        else:
            rho_averaged[mask] = rho_shell.mean()
    return rho_averaged


def calculate_atom_density(symbol, spin, basis="def2-svp", xc="PBE", grid_level=3):
    from pyscf import dft, gto

    mol = gto.M(
        atom=f"{symbol} 0 0 0",
        basis=basis,
        spin=int(spin),
        charge=0,
        verbose=0,
    )
    mf = dft.UKS(mol)
    mf.xc = xc
    mf.grids.level = int(grid_level)
    mf.kernel()

    coords = mf.grids.coords
    weights = mf.grids.weights
    dm = mf.make_rdm1()
    dm_tot = dm[0] + dm[1] if isinstance(dm, (tuple, list)) or np.asarray(dm).ndim == 3 else dm

    ao = mf._numint.eval_ao(mol, coords)
    rho = mf._numint.eval_rho(mol, ao, dm_tot)
    return coords, spherically_average_density(coords, rho, weights), weights


def gaussian_mixture_density_torch(r, Q, sigma):
    r2 = r ** 2
    denom = (torch.pi ** 1.5) * (sigma ** 3)
    exps = torch.exp(-r2.unsqueeze(1) / (sigma.unsqueeze(0) ** 2))
    return ((Q / denom).unsqueeze(0) * exps).sum(dim=1)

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-8
    coords_t = torch.from_numpy(coords).float().to(device)
    rho_t = torch.from_numpy(rho.astype(np.float32)).to(device)
    weights_t = torch.from_numpy(weights.astype(np.float32)).to(device)
    r = torch.norm(coords_t, dim=-1)

    electron_count = float(np.sum(rho * weights))
    print(f"Integrated electron count: {electron_count:.6f}")
    print(f"Enforcing Gaussian charge: sum(Q)={target_charge}")

    Q0 = np.full(n_comp, target_charge / n_comp, dtype=np.float32)
    sigma0 = np.linspace(0.1, 6.0, n_comp, dtype=np.float32)
    a = torch.nn.Parameter(torch.log(torch.from_numpy(Q0 + eps).to(device)))
    b = torch.nn.Parameter(torch.log(torch.from_numpy(sigma0 + eps).to(device)))

    optimizer = torch.optim.Adam([a, b], lr=0.1)
    for step in range(1500):
        optimizer.zero_grad()
        Q = normalized_charges(a, target_charge)
        sigma = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, sigma)
        loss = (((pred - rho_t) ** 2) * weights_t).sum() / (weights_t.sum() + eps)
        loss.backward()
        optimizer.step()
        if (step + 1) % 500 == 0:
            print(f"  Adam step {step + 1}: weighted L2={loss.item():.6e}")

    lbfgs = torch.optim.LBFGS([a, b], lr=0.5, max_iter=2000, history_size=15, line_search_fn="strong_wolfe")
    count = {"i": 0}

    def closure():
        lbfgs.zero_grad()
        Q = normalized_charges(a, target_charge)
        sigma = torch.exp(b)
        pred = gaussian_mixture_density_torch(r, Q, sigma)
        loss = (((pred - rho_t) ** 2) * weights_t).sum() / (weights_t.sum() + eps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a, b], max_norm=1.0)
        count["i"] += 1
        if count["i"] % 100 == 0:
            print(f"  LBFGS iter {count['i']}: weighted L2={loss.item():.6e}")
        return loss

    lbfgs.step(closure)
    Q_opt = normalized_charges(a, target_charge).detach().cpu().numpy()
    Q_opt = finalize_charges(Q_opt, target_charge)
    sigma_opt = torch.exp(b).detach().cpu().numpy()
    print(f"Final Gaussian charge: sum(Q)={math.fsum(Q_opt.tolist()):.12f}")
    return Q_opt, sigma_opt


def main():
    parser = argparse.ArgumentParser(description="Fit isolated-atom Gaussian core density parameters for VQM24 elements.")
    parser.add_argument("--elements", nargs="*", default=list(ELEMENT_SPINS), help="Element symbols to fit.")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--grid-level", type=int, default=3)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    for symbol in args.elements:
        if symbol not in ELEMENT_SPINS:
            raise ValueError(f"Unsupported element {symbol}; known elements: {sorted(ELEMENT_SPINS)}")
        print(f"\nFitting Gaussian density for {symbol} (spin={ELEMENT_SPINS[symbol]})")
        coords, rho, weights = calculate_atom_density(
            symbol,
            ELEMENT_SPINS[symbol],
            basis=args.basis,
            xc=args.xc,
            grid_level=args.grid_level,
        )
        n_comp = ELEMENT_N_COMP[symbol]
        print(f"  Using {n_comp} Gaussian components for {symbol}")
        Q, sigma = fit_gaussian_density(
            coords,
            rho,
            weights,
            n_comp=n_comp,
            target_charge=ELEMENT_ATOMIC_NUMBERS[symbol],
        )
        path = os.path.join(script_dir, f"gaussian_params_{symbol}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"Q": Q.tolist(), "sigma": sigma.tolist()}, f, indent=4)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
