#!/usr/bin/env python
"""Shared implementation for molecular-size scaling benchmarks.

The benchmark geometries are deterministic, extended conformations rather than
conformer-optimised structures.  This keeps molecule size as the primary
variable: no RDKit, external structure generator, or random conformer search
is required to reach approximately 1,000 atoms.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "test_scripts" / "results" / "scaling"
SYSTEMS = ("alkane", "peg")
CPU_DFT_REFERENCE_MAX_ATOMS = 256
CPU_DFT_REFERENCE_NUM_POINTS = 8

COMMON_FIELDS = (
    "benchmark",
    "geometry",
    "system",
    "monomers",
    "natm",
    "nao",
    "repeat",
    "status",
    "wall_seconds",
    "energy_kind",
    "energy_hartree",
    "homo_hartree",
    "lumo_hartree",
    "gap_hartree",
    "scf_converged",
    "scf_iterations",
    "n_grid_points",
    "dm_electron_count",
    "error",
)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("Cannot normalise a zero-length geometry vector")
    return vector / norm


def _place_from_internal(
    bond_atom: np.ndarray,
    angle_atom: np.ndarray,
    dihedral_atom: np.ndarray,
    bond_length: float,
    angle_degrees: float,
    dihedral_degrees: float,
) -> np.ndarray:
    """Place one atom from Z-matrix-style bond, angle and dihedral coordinates.

    The new atom is bonded to ``bond_atom``; its angle and dihedral references
    are the preceding two atoms.  This is the internal-coordinate operation
    used for every backbone atom after the first three.
    """
    theta = math.radians(angle_degrees)
    phi = math.radians(dihedral_degrees)
    bond_to_angle = _unit(angle_atom - bond_atom)
    angle_to_dihedral = _unit(dihedral_atom - angle_atom)
    plane_normal = _unit(np.cross(bond_to_angle, angle_to_dihedral))
    in_plane = _unit(np.cross(plane_normal, bond_to_angle))
    direction = (
        math.cos(theta) * bond_to_angle
        + math.sin(theta) * (
            math.cos(phi) * in_plane + math.sin(phi) * plane_normal
        )
    )
    return bond_atom + float(bond_length) * direction


def _trans_zmatrix_backbone(
    bond_lengths: list[float], bond_angles: list[float]
) -> np.ndarray:
    """Build a planar all-trans backbone using explicit internal coordinates.

    ``bond_angles[i]`` is the angle at backbone atom ``i``.  Successive
    backbone dihedrals are fixed to 180 degrees, giving a physically extended
    trans chain rather than a Cartesian-coordinate line.
    """
    number_atoms = len(bond_lengths) + 1
    if number_atoms == 1:
        return np.zeros((1, 3), dtype=np.float64)
    if len(bond_angles) != max(number_atoms - 2, 0):
        raise ValueError("A backbone needs one bond angle for every internal atom")

    positions = [np.zeros(3, dtype=np.float64)]
    positions.append(np.array([float(bond_lengths[0]), 0.0, 0.0]))
    if number_atoms == 2:
        return np.asarray(positions)

    first_angle = math.radians(bond_angles[0])
    positions.append(positions[1] + float(bond_lengths[1]) * np.array([
        math.cos(math.pi - first_angle), math.sin(math.pi - first_angle), 0.0,
    ]))
    for atom_index in range(3, number_atoms):
        positions.append(_place_from_internal(
            positions[-1], positions[-2], positions[-3],
            bond_lengths[atom_index - 1], bond_angles[atom_index - 2], 180.0,
        ))
    return np.asarray(positions)


def _hydrogen_directions(axis: np.ndarray, count: int) -> list[np.ndarray]:
    """Generate deterministic tetrahedral-like directions around a backbone atom."""
    if count == 0:
        return []
    axis = _unit(axis)
    trial = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(axis, trial))) > 0.9:
        trial = np.array([0.0, 1.0, 0.0])
    first = _unit(np.cross(axis, trial))
    second = _unit(np.cross(axis, first))
    if count == 1:
        return [axis]
    if count == 2:
        return [_unit(0.5 * axis + math.sqrt(0.75) * first),
                _unit(0.5 * axis - math.sqrt(0.75) * first)]
    if count == 3:
        # Each terminal C-H direction has dot(H, C--C) = -1/3.
        return [
            _unit((1.0 / 3.0) * axis + math.sqrt(8.0 / 9.0) * (
                math.cos(2.0 * math.pi * index / 3.0) * first
                + math.sin(2.0 * math.pi * index / 3.0) * second
            ))
            for index in range(3)
        ]
    raise ValueError(f"Unsupported hydrogen count: {count}")


def _add_hydrogens(
    symbols: list[str], heavy_positions: np.ndarray, hydrogen_counts: list[int]
) -> list[tuple[str, tuple[float, float, float]]]:
    """Attach valence-completing hydrogens to a connected heavy-atom chain."""
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (symbol, tuple(position)) for symbol, position in zip(symbols, heavy_positions)
    ]
    bonds = {(index, index + 1) for index in range(len(symbols) - 1)}
    for index, (symbol, hydrogen_count) in enumerate(zip(symbols, hydrogen_counts)):
        if not hydrogen_count:
            continue
        neighbour_vectors = []
        if index:
            neighbour_vectors.append(_unit(heavy_positions[index - 1] - heavy_positions[index]))
        if index + 1 < len(symbols):
            neighbour_vectors.append(_unit(heavy_positions[index + 1] - heavy_positions[index]))
        bond_length = 0.96 if symbol == "O" else 1.09
        if hydrogen_count == 2 and len(neighbour_vectors) == 2:
            # Solve H.C.neighbour angles simultaneously.  The two hydrogens
            # lie on opposite sides of the backbone plane, avoiding eclipsed
            # H--H contacts on adjacent CH2 groups.
            tetrahedral_cosine = -1.0 / 3.0
            first, second = neighbour_vectors
            base = (
                tetrahedral_cosine / (1.0 + float(np.dot(first, second)))
            ) * (first + second)
            normal = _unit(np.cross(first, second))
            normal_weight = math.sqrt(max(1.0 - float(np.dot(base, base)), 0.0))
            directions = [_unit(base + normal_weight * normal),
                          _unit(base - normal_weight * normal)]
        else:
            axis = -_unit(np.sum(neighbour_vectors, axis=0))
            directions = _hydrogen_directions(axis, hydrogen_count)
        for direction in directions:
            hydrogen_index = len(atoms)
            atoms.append(("H", tuple(heavy_positions[index] + bond_length * direction)))
            bonds.add((min(index, hydrogen_index), max(index, hydrogen_index)))
    _validate_geometry(atoms, bonds)
    return atoms


def _validate_geometry(
    atoms: list[tuple[str, tuple[float, float, float]]], bonds: set[tuple[int, int]]
) -> None:
    """Reject accidental non-bonded overlaps before an expensive SCF run."""
    coordinates = np.asarray([position for _, position in atoms], dtype=np.float64)
    displacement = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.linalg.norm(displacement, axis=-1)
    np.fill_diagonal(distances, np.inf)
    for first, second in bonds:
        distances[first, second] = np.inf
        distances[second, first] = np.inf

    symbols = np.asarray([symbol for symbol, _ in atoms])
    first_symbols = symbols[:, None]
    second_symbols = symbols[None, :]
    both_hydrogen = (first_symbols == "H") & (second_symbols == "H")
    either_hydrogen = (first_symbols == "H") | (second_symbols == "H")
    lower_bounds = np.where(both_hydrogen, 1.50, np.where(either_hydrogen, 1.35, 1.70))
    invalid = distances < lower_bounds
    if np.any(invalid):
        first, second = np.argwhere(invalid)[0]
        raise ValueError(
            f"Invalid non-bonded contact: {atoms[first][0]}[{first}]--"
            f"{atoms[second][0]}[{second}] = {distances[first, second]:.3f} A"
        )


def build_alkane(carbons: int) -> list[tuple[str, tuple[float, float, float]]]:
    """Build extended C_n H_(2n+2), with a deterministic all-trans-like backbone."""
    if carbons < 1:
        raise ValueError("An alkane needs at least one carbon")
    if carbons == 1:
        carbon = np.zeros((1, 3), dtype=np.float64)
        atoms = [("C", (0.0, 0.0, 0.0))]
        tetrahedral = np.asarray(
            [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64
        ) / math.sqrt(3.0)
        atoms.extend(("H", tuple(1.09 * direction)) for direction in tetrahedral)
        return atoms
    positions = _trans_zmatrix_backbone(
        [1.54] * (carbons - 1), [112.0] * (carbons - 2)
    )
    hydrogen_counts = [3] + [2] * (carbons - 2) + [3]
    return _add_hydrogens(["C"] * carbons, positions, hydrogen_counts)


def build_peg(repeats: int) -> list[tuple[str, tuple[float, float, float]]]:
    """Build extended HO-(CH2CH2O)_n-H (PEG) in a reproducible conformation."""
    if repeats < 1:
        raise ValueError("PEG needs at least one oxyethylene repeat")
    # O-C-C-O-C-C-...-O: n+1 oxygens and 2n carbons.
    symbols = ["O"]
    for _ in range(repeats):
        symbols.extend(("C", "C", "O"))
    bond_lengths = [
        1.43 if {symbols[index], symbols[index + 1]} == {"C", "O"} else 1.53
        for index in range(len(symbols) - 1)
    ]
    bond_angles = [
        112.0 if symbols[index] == "O" else 109.5
        for index in range(1, len(symbols) - 1)
    ]
    positions = _trans_zmatrix_backbone(bond_lengths, bond_angles)
    hydrogen_counts = [
        1 if symbol == "O" and (index == 0 or index == len(symbols) - 1)
        else 2 if symbol == "C" else 0
        for index, symbol in enumerate(symbols)
    ]
    return _add_hydrogens(symbols, positions, hydrogen_counts)


def system_atoms(system: str, monomers: int) -> list[tuple[str, tuple[float, float, float]]]:
    if system == "alkane":
        return build_alkane(monomers)
    if system == "peg":
        return build_peg(monomers)
    raise ValueError(f"Unknown system: {system}")


def system_atom_count(system: str, monomers: int) -> int:
    # C_nH_(2n+2) and C_(2n)H_(4n+2)O_(n+1), respectively.
    if system == "alkane":
        return 3 * monomers + 2
    if system == "peg":
        return 7 * monomers + 3
    raise ValueError(f"Unknown system: {system}")


def logarithmic_monomer_counts(system: str, max_atoms: int, num_points: int) -> list[int]:
    """Return unique integer sizes with small-molecule-dense logarithmic spacing."""
    if max_atoms < system_atom_count(system, 1):
        raise ValueError(f"--max-atoms is too small for the {system} minimum molecule")
    max_monomers = 1
    while system_atom_count(system, max_monomers + 1) <= max_atoms:
        max_monomers += 1
    raw = np.geomspace(1, max_monomers, num=max(num_points, 2))
    counts = {1, max_monomers}
    counts.update(int(round(value)) for value in raw)
    return sorted(count for count in counts if 1 <= count <= max_monomers)


def parse_systems(value: str) -> list[str]:
    systems = [entry.strip().lower() for entry in value.split(",") if entry.strip()]
    if not systems or any(system not in SYSTEMS for system in systems):
        raise ValueError("--systems must be a non-empty comma-separated subset of: alkane,peg")
    if len(systems) != len(set(systems)):
        raise ValueError("--systems contains duplicates")
    return systems


def default_model_num_points(system: str, max_atoms: int) -> int:
    """Match the default CPU-DFT log-space sampling density at a larger range."""
    minimum_atoms = system_atom_count(system, 1)
    reference_max_monomers = max(
        count for count in range(1, CPU_DFT_REFERENCE_MAX_ATOMS + 1)
        if system_atom_count(system, count) <= CPU_DFT_REFERENCE_MAX_ATOMS
    )
    reference_max_atoms = system_atom_count(system, reference_max_monomers)
    target_max_monomers = max(
        count for count in range(1, max_atoms + 1)
        if system_atom_count(system, count) <= max_atoms
    )
    target_max_atoms = system_atom_count(system, target_max_monomers)
    log_density = (CPU_DFT_REFERENCE_NUM_POINTS - 1) / math.log(
        reference_max_atoms / minimum_atoms
    )
    return max(2, 1 + int(round(log_density * math.log(target_max_atoms / minimum_atoms))))


def benchmark_num_points(
    systems: Iterable[str], max_atoms: int, requested: int | None, *, model: bool
) -> dict[str, int]:
    if requested is not None:
        return {system: requested for system in systems}
    if model:
        return {system: default_model_num_points(system, max_atoms) for system in systems}
    return {system: CPU_DFT_REFERENCE_NUM_POINTS for system in systems}


def add_common_arguments(parser: argparse.ArgumentParser, *, model: bool) -> None:
    parser.add_argument("--systems", default="alkane,peg", help="Comma-separated: alkane,peg")
    parser.add_argument("--repeats", type=int, default=3, help="Independent runs per size (default: 3).")
    parser.add_argument(
        "--num-points", type=int, default=None if model else CPU_DFT_REFERENCE_NUM_POINTS,
        help=(
            "Override logarithmic target sizes per system. CPU DFT defaults to 8; "
            "model benchmarks automatically preserve that CPU log-space density "
            "over their larger atom-count range."
        ),
    )
    parser.add_argument("--output", type=Path, default=None, help="Per-run CSV output path.")
    parser.add_argument("--summary-output", type=Path, default=None, help="Aggregate JSON output path.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Skip completed system/size/repeat rows.")
    mode.add_argument("--overwrite", action="store_true", help="Replace an existing output CSV.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first failed calculation.")
    if model:
        parser.add_argument("--max-atoms", type=int, default=1000,
                            help="Maximum atom count (must be <= 1000; default: 1000).")
        parser.add_argument("--grid-level", type=int, default=3,
                            help="Model-density grid level (default: 3).")
    else:
        parser.add_argument("--max-atoms", type=int, default=256,
                            help="Maximum atom count for CPU DFT (must be <= 300; default: 256).")
        parser.add_argument("--basis", default="def2-svp")
        parser.add_argument("--xc", default="PBE")
        parser.add_argument("--grid-level", type=int, default=3)
        parser.add_argument("--conv-tol", type=float, default=1e-9)
        parser.add_argument("--max-cycle", type=int, default=100)
        parser.add_argument("--threads", type=int, default=32,
                            help="PySCF CPU threads (default: 32).")
        parser.add_argument("--auxbasis", default=None,
                            help="Density-fitting auxiliary basis; PySCF default when omitted.")


def validate_common_args(args: argparse.Namespace, *, model: bool) -> list[str]:
    systems = parse_systems(args.systems)
    if args.repeats != 3:
        raise ValueError("This benchmark is defined as exactly three independent repeats; use --repeats 3")
    if args.num_points is not None and args.num_points < 2:
        raise ValueError("--num-points must be at least 2")
    if args.max_atoms <= 0:
        raise ValueError("--max-atoms must be positive")
    if model and args.max_atoms > 1000:
        raise ValueError("Model benchmarks are capped at 1000 atoms")
    if not model and args.max_atoms > 300:
        raise ValueError("CPU DFT benchmarks are capped at 300 atoms")
    if args.grid_level < 0:
        raise ValueError("--grid-level must be non-negative")
    if not model:
        if args.threads != 32:
            raise ValueError("CPU scaling benchmarks are defined for exactly 32 PySCF threads")
        if args.conv_tol <= 0.0 or args.max_cycle <= 0:
            raise ValueError("--conv-tol and --max-cycle must be positive")
    return systems


def resolve_output_paths(args: argparse.Namespace, benchmark: str) -> tuple[Path, Path]:
    output = args.output or DEFAULT_RESULTS_DIR / f"{benchmark}_all_trans_zmatrix.csv"
    if output.suffix.lower() != ".csv":
        raise ValueError("--output must end in .csv")
    summary = args.summary_output or output.with_suffix(".summary.json")
    return output, summary


def _completed_keys(path: Path) -> set[tuple[str, int, int]]:
    if not path.is_file() or not path.stat().st_size:
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(COMMON_FIELDS):
            raise ValueError(f"Cannot resume {path}: incompatible CSV fields")
        keys = [(row["system"], int(row["monomers"]), int(row["repeat"])) for row in reader]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Cannot resume {path}: duplicate system/size/repeat row")
    return set(keys)


def prepare_output(path: Path, args: argparse.Namespace) -> set[tuple[str, int, int]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists and args.resume:
        return _completed_keys(path)
    if exists and not args.overwrite:
        raise FileExistsError(f"Output already exists: {path}; pass --resume or --overwrite")
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=COMMON_FIELDS).writeheader()
    return set()


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=COMMON_FIELDS).writerow(record)
        handle.flush()


def blank_record(benchmark: str, system: str, monomers: int, repeat: int) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "geometry": "all_trans_internal_coordinates",
        "system": system,
        "monomers": monomers,
        "natm": system_atom_count(system, monomers),
        "nao": "",
        "repeat": repeat,
        "status": "error",
        "wall_seconds": "",
        "energy_kind": "",
        "energy_hartree": "",
        "homo_hartree": "",
        "lumo_hartree": "",
        "gap_hartree": "",
        "scf_converged": "",
        "scf_iterations": "",
        "n_grid_points": "",
        "dm_electron_count": "",
        "error": "",
    }


def write_summary(
    output: Path, summary_path: Path, *, benchmark: str, config: dict[str, Any]
) -> None:
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, int, int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["system"], int(row["monomers"]), int(row["natm"]), row["status"])].append(row)
    aggregate = []
    for (system, monomers, natm, status), members in sorted(groups.items()):
        times = [float(member["wall_seconds"]) for member in members if member["wall_seconds"]]
        energies = [float(member["energy_hartree"]) for member in members if member["energy_hartree"]]
        homo_energies = [float(member["homo_hartree"]) for member in members if member["homo_hartree"]]
        lumo_energies = [float(member["lumo_hartree"]) for member in members if member["lumo_hartree"]]
        gaps = [float(member["gap_hartree"]) for member in members if member["gap_hartree"]]
        aggregate.append({
            "system": system,
            "monomers": monomers,
            "natm": natm,
            "status": status,
            "n_runs": len(members),
            "mean_wall_seconds": float(np.mean(times)) if times else None,
            "std_wall_seconds": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0 if times else None,
            "mean_energy_hartree": float(np.mean(energies)) if energies else None,
            "mean_homo_hartree": float(np.mean(homo_energies)) if homo_energies else None,
            "mean_lumo_hartree": float(np.mean(lumo_energies)) if lumo_energies else None,
            "mean_gap_hartree": float(np.mean(gaps)) if gaps else None,
        })
    payload = {
        "benchmark": benchmark,
        "config": config,
        "per_run_results": str(output),
        "n_runs": len(rows),
        "n_success": sum(row["status"] == "ok" for row in rows),
        "n_errors": sum(row["status"] != "ok" for row in rows),
        "aggregates": aggregate,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def iter_benchmark_points(
    systems: Iterable[str], max_atoms: int, num_points: dict[str, int], completed: set[tuple[str, int, int]]
) -> Iterable[tuple[str, int, int]]:
    for system in systems:
        for monomers in logarithmic_monomer_counts(system, max_atoms, num_points[system]):
            for repeat in range(1, 4):
                if (system, monomers, repeat) not in completed:
                    yield system, monomers, repeat


def track_scf_cycles(mf: Any) -> None:
    mf._scaling_cycles = 0
    old_callback = mf.callback

    def callback(envs: dict[str, Any]) -> None:
        cycle = envs.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            mf._scaling_cycles = max(mf._scaling_cycles, int(cycle) + 1)
        else:
            mf._scaling_cycles += 1
        if old_callback is not None:
            old_callback(envs)

    mf.callback = callback


def run_cpu_benchmark(args: argparse.Namespace, density_fit: bool) -> None:
    systems = validate_common_args(args, model=False)
    benchmark = "pyscf_cpu_density_fit" if density_fit else "pyscf_cpu"
    output, summary_path = resolve_output_paths(args, benchmark)
    completed = prepare_output(output, args)

    from pyscf import dft, gto, lib

    lib.num_threads(32)
    point_counts = benchmark_num_points(systems, args.max_atoms, args.num_points, model=False)
    config = {
        "systems": systems, "max_atoms": args.max_atoms, "num_points_by_system": point_counts,
        "repeats": 3, "threads": 32, "basis": args.basis, "xc": args.xc,
        "grid_level": args.grid_level, "conv_tol": args.conv_tol,
        "max_cycle": args.max_cycle, "density_fit": density_fit,
        "auxbasis": args.auxbasis,
        "geometry": "all_trans_internal_coordinates",
    }
    print(f"{benchmark}: writing results to {output}")
    for system, monomers, repeat in iter_benchmark_points(
        systems, args.max_atoms, point_counts, completed
    ):
        record = blank_record(benchmark, system, monomers, repeat)
        try:
            atoms = system_atoms(system, monomers)
            mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", verbose=0)
            mf = dft.RKS(mol, xc=args.xc)
            if density_fit:
                mf = mf.density_fit(auxbasis=args.auxbasis) if args.auxbasis else mf.density_fit()
            mf.init_guess = "minao"
            mf.grids.level = args.grid_level
            mf.conv_tol = args.conv_tol
            mf.max_cycle = args.max_cycle
            track_scf_cycles(mf)
            started = time.perf_counter()
            energy = mf.kernel()
            elapsed = time.perf_counter() - started
            energy = energy.get() if hasattr(energy, "get") else energy
            record.update({
                "nao": mol.nao_nr(),
                "status": "ok",
                "wall_seconds": f"{elapsed:.8f}",
                "energy_kind": "converged_dft_total",
                "energy_hartree": f"{float(energy):.16g}",
                "scf_converged": str(bool(mf.converged)),
                "scf_iterations": int(getattr(mf, "_scaling_cycles", 0)),
                "n_grid_points": len(mf.grids.coords),
            })
            print(
                f"{benchmark} {system} n={monomers} atoms={mol.natm} repeat={repeat}: "
                f"{elapsed:.2f}s, converged={mf.converged}"
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}".replace("\n", " ")
            print(f"ERROR {benchmark} {system} n={monomers} repeat={repeat}: {record['error']}")
            if args.fail_fast:
                append_record(output, record)
                raise
        finally:
            gc.collect()
        append_record(output, record)
    write_summary(output, summary_path, benchmark=benchmark, config=config)
    print(f"Wrote summary: {summary_path}")


def run_model_benchmark(args: argparse.Namespace, derivative: str) -> None:
    systems = validate_common_args(args, model=True)
    if derivative not in {"autograd", "hybrid7"}:
        raise ValueError(f"Unknown PaiNN derivative method: {derivative}")
    if derivative == "hybrid7" and args.model != "painn":
        raise ValueError("hybrid7 is implemented only for --model painn")
    benchmark = f"model_dm_{args.model}_{args.dataset}_{derivative}"
    output, summary_path = resolve_output_paths(args, benchmark)
    completed = prepare_output(output, args)

    import torch
    from pyscf import gto
    from model_density_matrix import load_model_and_params, predict_density_and_dm

    requested = torch.device(args.device)
    if requested.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Model density-matrix scaling requires CUDA; pass --device cuda:N")
    device = torch.device(f"cuda:{requested.index or 0}")
    torch.cuda.set_device(device)
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError("CuPy/GPU4PySCF is required for model density-matrix scaling") from exc
    cp.cuda.Device(device.index).use()
    point_counts = benchmark_num_points(systems, args.max_atoms, args.num_points, model=True)

    load_started = time.perf_counter()
    model, params, _, checkpoint = load_model_and_params(
        args.model, args.dataset, checkpoint_path=args.checkpoint,
        device=device, lebedev_order=args.lebedev_order,
    )
    load_seconds = time.perf_counter() - load_started
    config = {
        "systems": systems, "max_atoms": args.max_atoms, "num_points_by_system": point_counts,
        "repeats": 3, "model": args.model, "dataset": args.dataset,
        "checkpoint": checkpoint, "device": str(device), "grid_level": args.grid_level,
        "painn_derivative": derivative, "painn_fd_step": args.painn_fd_step,
        "painn_grid_chunk_size": args.painn_grid_chunk_size,
        "model_load_seconds_excluded_from_runs": load_seconds,
        "geometry": "all_trans_internal_coordinates",
        "energy_note": "HOMO/LUMO/gap are one-shot model-DM orbital energies, not SCF total energies.",
    }
    print(f"{benchmark}: model loaded in {load_seconds:.2f}s; writing results to {output}")
    for system, monomers, repeat in iter_benchmark_points(
        systems, args.max_atoms, point_counts, completed
    ):
        record = blank_record(benchmark, system, monomers, repeat)
        try:
            atoms = system_atoms(system, monomers)
            mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", verbose=0)
            started = time.perf_counter()
            prediction = predict_density_and_dm(
                args.model, model, mol, params, device=device,
                grid_level=args.grid_level, chunk_size=args.painn_grid_chunk_size,
                xc=args.xc, painn_derivative=derivative,
                painn_fd_step=args.painn_fd_step, painn_report_chunks=False,
            )
            elapsed = time.perf_counter() - started
            dm_model = np.asarray(prediction[5], dtype=np.float64)
            homo, lumo, gap = prediction[6]
            overlap = mol.intor("int1e_ovlp")
            electron_count = float(np.einsum("ij,ji->", dm_model, overlap))
            record.update({
                "nao": mol.nao_nr(),
                "status": "ok",
                "wall_seconds": f"{elapsed:.8f}",
                "energy_kind": "one_shot_model_dm_frontier_orbitals",
                "homo_hartree": f"{float(homo):.16g}",
                "lumo_hartree": f"{float(lumo):.16g}",
                "gap_hartree": f"{float(gap):.16g}",
                "n_grid_points": len(prediction[3]),
                "dm_electron_count": f"{electron_count:.12g}",
            })
            print(
                f"{benchmark} {system} n={monomers} atoms={mol.natm} repeat={repeat}: "
                f"{elapsed:.2f}s, gap={float(gap):.6f} Ha"
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}".replace("\n", " ")
            print(f"ERROR {benchmark} {system} n={monomers} repeat={repeat}: {record['error']}")
            if args.fail_fast:
                append_record(output, record)
                raise
        finally:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
            gc.collect()
        append_record(output, record)
    write_summary(output, summary_path, benchmark=benchmark, config=config)
    print(f"Wrote summary: {summary_path}")


def cpu_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_common_arguments(parser, model=False)
    return parser


def model_parser(description: str, *, hybrid7: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_common_arguments(parser, model=True)
    parser.add_argument("--model", choices=("painn",), default="painn")
    parser.add_argument("--dataset", choices=("qm9",), default="qm9",
                        help="Scaling is defined for the QM9-trained model.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--xc", default="PBE")
    parser.add_argument("--lebedev-order", type=int, default=11)
    parser.add_argument("--painn-grid-chunk-size", type=int, default=0)
    parser.add_argument("--painn-fd-step", type=float, default=0.04)
    if hybrid7:
        parser.set_defaults(model="painn")
    return parser
