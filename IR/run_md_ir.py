"""
run_md_ir.py — Run NVT + NVE molecular dynamics using ANI-1ccx ML potential for IR spectra conformation sampling

Pipeline:
    1. Generate initial 3D structure from SMILES (RDKit MMFF94 optimization)
    2. 10 ps NVT (300 K) pre-equilibration using ANI-1ccx potential energy surface
    3. Run 50 ps NVE to generate trajectory, saving every 2 steps (1 fs sampling interval)
    4. Save trajectory as xyz format for subsequent IR spectra calculations

Usage:
    python run_md_ir.py --smiles "CC(=O)O"              # Acetic acid
    python run_md_ir.py --smiles "c1ccccc1" --tag benzene
    python run_md_ir.py --smiles "CCCCCC" --device cpu  # Force CPU

Dependencies:
    pip install torchani ase rdkit torch
"""

import argparse
import sys
import os
import time
import numpy as np

# ──────────────────────────────────────────────────────────────
# Path settings: import smiles_to_3d
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SMILES_MODULE_DIR = os.path.join(SCRIPT_DIR, "..", "large_molecules_energy")
sys.path.insert(0, SMILES_MODULE_DIR)

from smiles_to_3d import smiles_to_atoms  # noqa: E402

# ──────────────────────────────────────────────────────────────
# ASE & ANI
# ──────────────────────────────────────────────────────────────
from ase import Atoms
from ase.io import write as ase_write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase import units


def build_ase_atoms(smiles: str, num_confs: int = 50) -> Atoms:
    """Build ASE Atoms object from SMILES."""
    print(f"[1/4] Generate 3D structure from SMILES: {smiles}")
    atom_list = smiles_to_atoms(smiles, num_confs=num_confs)

    symbols = [sym for sym, _ in atom_list]
    positions = [list(pos) for _, pos in atom_list]

    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.center(vacuum=10.0)  # Add vacuum layer, non-periodic system
    print(f"    Number of atoms: {len(atoms)}")
    return atoms


def load_ani_calculator(device: str = "cuda"):
    """Load ANI-1ccx calculator."""
    print(f"[2/4] Loading ANI-1ccx calculator (device={device}) ...")
    try:
        import torch
        import torchani
        device_obj = torch.device(device)
        model = torchani.models.ANI1ccx().to(device_obj)
        calc = model.ase()
        print("    ANI-1ccx loaded successfully.")
        return calc
    except Exception as e:
        print(f"    Failed to load ANI-1ccx: {e}")
        raise


def run_nvt_equilibration(
    atoms: Atoms,
    temperature_K: float = 300.0,
    timestep_fs: float = 0.2,
    total_time_ps: float = 10.0,
    friction: float = 0.01,   # Langevin damping coefficient, unit 1/fs
    log_interval_steps: int = 200,
    output_dir: str = ".",
) -> Atoms:
    """
    Run Langevin NVT equilibration.

    Parameters:
        atoms         : ASE Atoms with calculator
        temperature_K : Target temperature (K)
        timestep_fs   : Integration timestep (fs)
        total_time_ps : Total run time (ps)
        friction      : Langevin friction coefficient (1/fs)
        log_interval_steps: Number of steps between logging progress
        output_dir    : Output directory for log files
    """
    dt = timestep_fs * units.fs
    total_steps = int(total_time_ps * 1000 / timestep_fs)  # ps → fs → steps

    print(f"\n[3/4] NVT Equilibration ({total_time_ps} ps, {temperature_K} K, dt={timestep_fs} fs)")
    print(f"    Total steps: {total_steps}")

    # Initialize velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    Stationary(atoms)    # Remove center of mass translation
    ZeroRotation(atoms)  # Remove overall rotation

    dyn = Langevin(
        atoms,
        timestep=dt,
        temperature_K=temperature_K,
        friction=friction / units.fs,
    )

    log_path = os.path.join(output_dir, "nvt_equilibration.log")
    traj_path = os.path.join(output_dir, "nvt_equilibration.traj")

    # Write log
    dyn.attach(
        MDLogger(dyn, atoms, log_path, header=True, stress=False, peratom=False),
        interval=log_interval_steps,
    )
    # Save trajectory (only used for checking equilibration, sparse saving)
    traj = Trajectory(traj_path, "w", atoms)
    dyn.attach(traj.write, interval=log_interval_steps)

    # Progress printing
    def print_progress():
        step = dyn.get_number_of_steps()
        sim_time_ps = step * timestep_fs / 1000.0
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        temp = ekin / (1.5 * len(atoms) * units.kB)
        print(f"    NVT  step={step:>7d}  t={sim_time_ps:.3f} ps  "
              f"Epot={epot:.4f} eV  T={temp:.1f} K")

    dyn.attach(print_progress, interval=log_interval_steps)

    t0 = time.time()
    dyn.run(total_steps)
    traj.close()
    elapsed = time.time() - t0
    print(f"    NVT Completed in {elapsed:.1f} s")
    return atoms


def run_nve_production(
    atoms: Atoms,
    timestep_fs: float = 0.2,
    total_time_ps: float = 50.0,
    save_every_steps: int = 5,   # Save every 5 steps, i.e., every 1 fs
    log_interval_steps: int = 200,
    output_dir: str = ".",
) -> str:
    """
    Run NVE production trajectory.

    Parameters:
        save_every_steps : Save frame every N steps (5 steps * 0.2fs = 1 fs sampling interval)
        output_dir       : Output directory
    
    Returns:
        Path to the saved xyz trajectory file
    """
    dt = timestep_fs * units.fs
    total_steps = int(total_time_ps * 1000 / timestep_fs)  # ps → fs → steps

    n_frames = total_steps // save_every_steps
    print(f"\n[4/4] NVE Production ({total_time_ps} ps, dt={timestep_fs} fs)")
    print(f"    Total steps: {total_steps}")
    print(f"    Save interval: Every {save_every_steps} steps ({save_every_steps * timestep_fs:.1f} fs)")
    print(f"    Estimated frames: {n_frames}")

    log_path  = os.path.join(output_dir, "nve_production.log")
    traj_path = os.path.join(output_dir, "nve_production.traj")
    xyz_path  = os.path.join(output_dir, "nve_production.xyz")

    # Before entering NVE, manually remove COM translation and rotation accumulated during NVT to get pure vibrational spectra
    Stationary(atoms)
    ZeroRotation(atoms)

    dyn = VelocityVerlet(atoms, timestep=dt)

    dyn.attach(
        MDLogger(dyn, atoms, log_path, header=True, stress=False, peratom=False),
        interval=log_interval_steps,
    )

    traj = Trajectory(traj_path, "w", atoms)
    dyn.attach(traj.write, interval=save_every_steps)

    # Progress printing
    def print_progress():
        step = dyn.get_number_of_steps()
        sim_time_ps = step * timestep_fs / 1000.0
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        temp = ekin / (1.5 * len(atoms) * units.kB)
        print(f"    NVE  step={step:>7d}  t={sim_time_ps:.3f} ps  "
              f"Epot={epot:.4f} eV  T={temp:.1f} K")

    dyn.attach(print_progress, interval=log_interval_steps)

    t0 = time.time()
    dyn.run(total_steps)
    traj.close()
    elapsed = time.time() - t0
    print(f"    NVE Completed in {elapsed:.1f} s")

    # Convert .traj to xyz
    print(f"\n    Converting trajectory to xyz format: {xyz_path}")
    _convert_traj_to_xyz(traj_path, xyz_path)

    return xyz_path


def _convert_traj_to_xyz(traj_path: str, xyz_path: str):
    """Convert ASE .traj file to multi-frame xyz file."""
    from ase.io import read as ase_read
    frames = ase_read(traj_path, index=":")
    ase_write(xyz_path, frames, format="extxyz")
    print(f"    Successfully wrote {len(frames)} frames to: {xyz_path}")


# ──────────────────────────────────────────────────────────────
# MDLogger (Inline version to avoid extra dependencies)
# ──────────────────────────────────────────────────────────────
class MDLogger:
    """Lightweight MD logger for steps, time, temp, Epot, Ekin, Etot."""

    def __init__(self, dyn, atoms, logfile, header=True, stress=False, peratom=False):
        self.dyn = dyn
        self.atoms = atoms
        self.logfile = logfile
        self.header_written = False
        self.header = header
        self._file = None

    def __call__(self):
        if self._file is None:
            self._file = open(self.logfile, "w", buffering=1)
            if self.header:
                self._file.write(
                    f"{'Step':>8s}  {'Time/ps':>10s}  {'Temp/K':>10s}  "
                    f"{'Epot/eV':>14s}  {'Ekin/eV':>14s}  {'Etot/eV':>14s}\n"
                )

        step = self.dyn.get_number_of_steps()
        # Get timestep
        dt_fs = self.dyn.dt / units.fs if hasattr(self.dyn, "dt") else 0.2
        t_ps = step * dt_fs / 1000.0
        epot = self.atoms.get_potential_energy()
        ekin = self.atoms.get_kinetic_energy()
        temp = ekin / (1.5 * len(self.atoms) * units.kB)
        etot = epot + ekin

        self._file.write(
            f"{step:>8d}  {t_ps:>10.4f}  {temp:>10.2f}  "
            f"{epot:>14.6f}  {ekin:>14.6f}  {etot:>14.6f}\n"
        )

    def __del__(self):
        if self._file is not None:
            self._file.close()


# ──────────────────────────────────────────────────────────────
# Command Line Interface
# ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run NVT+NVE molecular dynamics using ANI-1ccx ML potential for IR spectra sampling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_md_ir.py --smiles "CC(=O)O"                        # Acetic acid
  python run_md_ir.py --smiles "c1ccccc1" --tag benzene         # Benzene
  python run_md_ir.py --smiles "CCCCCC" --device cpu            # Force CPU
  python run_md_ir.py --smiles "CC(=O)O" --num-confs 100        # More conformation searches
        """
    )
    parser.add_argument("--smiles", required=True, help="SMILES string of the molecule")
    parser.add_argument("--tag",    default=None,  help="Output directory tag (defaults to sanitized SMILES string)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Compute device (default cuda, falls back to cpu if no GPU available)")
    parser.add_argument("--num-confs", type=int, default=50,
                        help="Number of RDKit conformation searches (default 50)")
    parser.add_argument("--temperature", type=float, default=300.0,
                        help="NVT target temperature K (default 300 K)")
    parser.add_argument("--timestep", type=float, default=0.2,
                        help="Integration timestep fs (default 0.2 fs)")
    parser.add_argument("--nvt-time", type=float, default=10.0,
                        help="NVT equilibration time ps (default 10 ps)")
    parser.add_argument("--nve-time", type=float, default=50.0,
                        help="NVE production time ps (default 50 ps)")
    parser.add_argument("--save-every", type=int, default=5,
                        help="Save NVE frame every N steps (default 5, i.e., 1 fs interval)")
    return parser.parse_args()


def sanitize_tag(smiles: str) -> str:
    """Sanitize SMILES to a valid directory name."""
    import re
    tag = re.sub(r"[^A-Za-z0-9_\-]", "_", smiles)
    return tag[:40]  # Truncate to avoid path too long


def main():
    args = parse_args()

    # Determine output directory
    tag = args.tag if args.tag else sanitize_tag(args.smiles)
    output_dir = os.path.join(SCRIPT_DIR, f"results_{tag}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  ANI MD → IR Conformation Sampling")
    print(f"  SMILES   : {args.smiles}")
    print(f"  Out Dir  : {output_dir}")
    print(f"  Device   : {args.device}")
    print(f"{'='*60}\n")

    # Save run parameters
    params_path = os.path.join(output_dir, "run_params.txt")
    with open(params_path, "w") as f:
        f.write(f"SMILES      : {args.smiles}\n")
        f.write(f"Temperature : {args.temperature} K\n")
        f.write(f"Timestep    : {args.timestep} fs\n")
        f.write(f"NVT time    : {args.nvt_time} ps\n")
        f.write(f"NVE time    : {args.nve_time} ps\n")
        f.write(f"Save every  : {args.save_every} steps ({args.save_every * args.timestep:.1f} fs)\n")
        f.write(f"Device      : {args.device}\n")

    # ── Step 1: Generate initial structure
    atoms = build_ase_atoms(args.smiles, num_confs=args.num_confs)

    # Save initial structure
    init_xyz = os.path.join(output_dir, "initial_structure.xyz")
    ase_write(init_xyz, atoms, format="extxyz")
    print(f"    Initial structure saved: {init_xyz}")

    # ── Step 2: Load ANI calculator
    device = args.device
    try:
        calc = load_ani_calculator(device=device)
    except Exception:
        if device == "cuda":
            print("    CUDA unavailable, falling back to CPU ...")
            device = "cpu"
            calc = load_ani_calculator(device=device)
        else:
            raise

    atoms.calc = calc

    # ── Step 3: NVT Equilibration
    atoms = run_nvt_equilibration(
        atoms,
        temperature_K=args.temperature,
        timestep_fs=args.timestep,
        total_time_ps=args.nvt_time,
        output_dir=output_dir,
    )

    # Save NVT end structure
    nvt_end_xyz = os.path.join(output_dir, "nvt_end_structure.xyz")
    ase_write(nvt_end_xyz, atoms, format="extxyz")
    print(f"    NVT end state saved: {nvt_end_xyz}")

    # ── Step 4: NVE Production
    xyz_path = run_nve_production(
        atoms,
        timestep_fs=args.timestep,
        total_time_ps=args.nve_time,
        save_every_steps=args.save_every,
        output_dir=output_dir,
    )

    print(f"\n{'='*60}")
    print(f"  MD simulation completed!")
    print(f"  NVE Trajectory: {xyz_path}")
    print(f"  Ready for subsequent IR spectra calculations (dipole autocorrelation function method)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
