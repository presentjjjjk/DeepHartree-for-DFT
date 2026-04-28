"""
smiles_to_3d.py — Generate 3D coordinates from SMILES strings

Dependencies:
    pip install rdkit

Usage:
    # Run as a script directly:
    python smiles_to_3d.py "CCCCCC"                     # Hexane
    python smiles_to_3d.py "c1ccccc1" --output benzene.xyz
    python smiles_to_3d.py "CC(=O)O" --format pyscf    # Output PySCF atom string

    # Import as a module:
    from smiles_to_3d import smiles_to_atoms
    atoms = smiles_to_atoms("CCCCCC")   # Return PySCF compatible atom list
"""

import argparse
import sys

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors
except ImportError:
    print("Error: RDKit not found, please install first: pip install rdkit")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────
# Core Functions
# ──────────────────────────────────────────────────────────────

def smiles_to_mol3d(smiles: str, num_confs: int = 10, seed: int = 42):
    """
    Convert SMILES to RDKit Mol object with 3D coordinates.

    Steps:
        1. Parse SMILES and add hydrogens
        2. Generate multiple conformations using ETKDG algorithm
        3. Optimize all conformations using MMFF94 force field
        4. Return the conformation with the lowest energy

    Parameters:
        smiles   : SMILES string
        num_confs: Number of conformations to generate (more increases chance of finding a good one)
        seed     : Random seed for reproducibility

    Returns:
        (mol, conf_id) — RDKit Mol with 3D coordinates and the best conformation ID
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles!r}")

    mol = Chem.AddHs(mol)  # Explicitly add hydrogens, required for 3D embedding

    # ── Progressive Embedding Strategy, suitable for rigid macrocycles/symmetric systems (e.g., fullerenes) ──────────
    conf_ids = []

    # Strategy 1: ETKDGv3 (Standard)
    if len(conf_ids) == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 0
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))

    # Strategy 2: ETKDGv3 + Random initial coordinates (suitable for highly symmetric/rigid systems)
    if len(conf_ids) == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 0
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))

    # Strategy 3: ETKDGv2 + Random coordinates (compatible with legacy behavior)
    if len(conf_ids) == 0:
        params = AllChem.ETKDGv2()
        params.randomSeed = seed
        params.numThreads = 0
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))

    # Strategy 4: Single conformation + Random coordinates (Last resort)
    if len(conf_ids) == 0:
        params = AllChem.EmbedParameters()
        params.randomSeed = seed
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol, params)
        if cid >= 0:
            conf_ids = [cid]

    if len(conf_ids) == 0:
        raise RuntimeError(
            f"3D embedding failed (SMILES: {smiles!r}).\n"
            "All embedding strategies have been tried, please check the validity of the SMILES."
        )

    # Optimize all conformations with MMFF94 force field and take the lowest energy
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, mmffVariant="MMFF94", numThreads=0)

    # results: list of (not_converged, energy); energy=-1 indicates optimization failure
    best_conf_id = conf_ids[0]
    best_energy = float("inf")
    for i, (not_converged, energy) in enumerate(results):
        if i < len(conf_ids) and energy >= 0 and energy < best_energy:
            best_energy = energy
            best_conf_id = conf_ids[i]

    return mol, best_conf_id


def mol3d_to_atoms(mol, conf_id: int = 0) -> list[tuple[str, tuple[float, float, float]]]:
    """
    Extract atomic symbols and 3D coordinates from RDKit Mol.

    Returns:
        [(symbol, (x, y, z)), ...] — Coordinates unit: Angstrom
    """
    conf = mol.GetConformer(conf_id)
    atoms = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append((symbol, (pos.x, pos.y, pos.z)))
    return atoms


def smiles_to_atoms(smiles: str, num_confs: int = 10, seed: int = 42
                    ) -> list[tuple[str, tuple[float, float, float]]]:
    """
    One-step interface: SMILES → Atom list.
    """
    mol, conf_id = smiles_to_mol3d(smiles, num_confs=num_confs, seed=seed)
    return mol3d_to_atoms(mol, conf_id)


def smiles_to_atoms_two_confs(smiles: str, num_confs: int = 10, seed: int = 42):
    """
    Extract the lowest energy and highest energy conformations from the generated conformations.
    
    Returns:
        atoms_low, atoms_high
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles!r}")

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)

    if len(conf_ids) < 2:
        raise RuntimeError(f"Failed to generate at least two conformations (SMILES: {smiles!r}).")

    results = AllChem.MMFFOptimizeMoleculeConfs(mol, mmffVariant="MMFF94", numThreads=0)

    valid_confs = []
    for conf_id, (not_converged, energy) in enumerate(results):
        if energy >= 0:
            valid_confs.append((conf_ids[conf_id], energy))
    
    if len(valid_confs) < 2:
        raise RuntimeError("Insufficient valid conformations (less than two).")

    # Sort by energy
    valid_confs.sort(key=lambda x: x[1])
    
    best_conf_id = valid_confs[0][0]
    worst_conf_id = valid_confs[-1][0]

    atoms_low = mol3d_to_atoms(mol, best_conf_id)
    atoms_high = mol3d_to_atoms(mol, worst_conf_id)
    
    return atoms_low, atoms_high


# ──────────────────────────────────────────────────────────────
# Format Conversion Helper Functions
# ──────────────────────────────────────────────────────────────

def atoms_to_pyscf_str(atoms: list) -> str:
    """
    Convert atom list to the multiline string required by PySCF gto.M(atom=...).

    Example output:
        C   -1.234567   0.000000   0.000000
        H   -0.678901   1.023456   0.000000
        ...
    """
    lines = []
    for sym, (x, y, z) in atoms:
        lines.append(f"{sym:<3}  {x:>14.8f}  {y:>14.8f}  {z:>14.8f}")
    return "\n".join(lines)


def atoms_to_xyz(atoms: list, smiles: str = "") -> str:
    """
    Convert atom list to standard .xyz file format string.
    """
    n = len(atoms)
    lines = [str(n), f"Generated from SMILES: {smiles}"]
    for sym, (x, y, z) in atoms:
        lines.append(f"{sym:<3}  {x:>14.8f}  {y:>14.8f}  {z:>14.8f}")
    return "\n".join(lines)


def get_charge_and_spin(smiles: str) -> tuple[int, int]:
    """
    Infer molecular charge and spin multiplicity (spin = 2S) from SMILES.

    Note:
        - For most organic molecules, charge=0, spin=0 (singlet)
        - Charged SMILES like [NH4+] will be correctly identified
        - Radicals require manual spin setting
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0

    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())

    # Spin: RDKit doesn't track spin, default to singlet
    # If molecule has odd electrons, set spin=1 (doublet)
    num_electrons = sum(atom.GetAtomicNum() for atom in Chem.AddHs(mol).GetAtoms()) - charge
    spin = num_electrons % 2  # 0 = singlet, 1 = doublet

    return charge, spin


# ──────────────────────────────────────────────────────────────
# Command Line Interface
# ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate 3D coordinates from SMILES",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python smiles_to_3d.py "CCCCCC"                        # Hexane, print PySCF format
  python smiles_to_3d.py "c1ccccc1" --format xyz         # Benzene, print xyz format
  python smiles_to_3d.py "CC(=O)O" --output acetic.xyz   # Acetic acid, save as xyz file
  python smiles_to_3d.py "CCCCCC" --num-confs 50         # Generate 50 conformations and take the best
        """
    )
    parser.add_argument("smiles", help="Input SMILES string")
    parser.add_argument(
        "--format", choices=["pyscf", "xyz"], default="pyscf",
        help="Output format: pyscf (default) or xyz"
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Save to file (prints to terminal if not specified)"
    )
    parser.add_argument(
        "--num-confs", type=int, default=10,
        help="Number of generated conformations, default 10 (50~200 recommended for complex molecules)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed, default 42"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    smiles = args.smiles

    print(f"SMILES: {smiles}")
    print(f"Generating 3D coordinates (num_confs={args.num_confs}, seed={args.seed}) ...")

    atoms = smiles_to_atoms(smiles, num_confs=args.num_confs, seed=args.seed)
    charge, spin = get_charge_and_spin(smiles)

    print(f"Atoms: {len(atoms)}  | Charge: {charge}  | Spin: {spin}\n")

    # Convert to target format
    if args.format == "pyscf":
        output = atoms_to_pyscf_str(atoms)
        header = f"# PySCF atom string (can be pasted directly into the atom= parameter of gto.M)\n"
        header += f"# mol = gto.M(atom='''\n"
        header += "\n".join(f"# {line}" for line in output.splitlines()) + "\n"
        header += f"# ''', basis='def2-svp', charge={charge}, spin={spin})\n\n"
        content = header + output
    else:  # xyz
        output = atoms_to_xyz(atoms, smiles)
        content = output

    # Output
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(content + "\n")
        print(f"Saved to: {args.output}")
    else:
        print(content)


if __name__ == "__main__":
    main()
