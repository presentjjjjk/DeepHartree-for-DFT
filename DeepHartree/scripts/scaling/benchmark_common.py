#!/usr/bin/env python
"""Shared implementation for molecular-size scaling benchmarks.

The benchmark geometries are deterministic, extended conformations rather than
conformer-optimised structures.  This keeps molecule size as the primary
variable: no RDKit, external structure generator, or random conformer search
is required to reach the first member of each family above 1,000 atoms.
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


SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
QM9_PROJECT = DEEPHARTREE_DIR / "painn_qm9_l1"
DEFAULT_CHECKPOINT = QM9_PROJECT / "training_results" / "best_model.pth"
DEFAULT_FIXED_PARAMETERS = QM9_PROJECT / "core_density_fitting"
DEFAULT_SAMPLES = SCRIPT_DIR / "samples.json"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
SYSTEMS = ("alkane", "peg")
MIN_SAMPLE_ATOMS = 40
TARGET_MAX_ATOMS = 1000
HYBRID7_STEP_BOHR = 0.03
DENSITY_SCREEN_EPS = 1.0e-9
DEFAULT_AD_RADIAL_EPSILON_BOHR = 0.03
FMM_SHELL_THRESHOLD = 400
DEFAULT_MODEL_CHUNK_SIZE = 10_000
DEFAULT_AO_BLOCK_SIZE = 4096
GPU_POOL_FRACTION = 0.80
MIN_FIELD_FREE_BYTES = 2 * 1024**3
HYBRID_COARSE_GRID_LEVEL = 0
HYBRID_GLOBAL_XC_GRID_LEVEL = 3
MODEL_METHODS = (
    "ad",
    "hybrid",
)
PYSCF_METHODS = (
    "pyscf-cpu",
    "pyscf-cpu-df",
    "pyscf-gpu",
    "pyscf-gpu-df",
)
METHODS = MODEL_METHODS + PYSCF_METHODS

COMMON_FIELDS = (
    "benchmark",
    "sample_id",
    "geometry",
    "system",
    "monomers",
    "natm",
    "nao",
    "repeat",
    "status",
    "wall_seconds",
    "grid_seconds",
    "density_inference_seconds",
    "dm_construction_seconds",
    "analytic_global_j_seconds",
    "fine_global_xc_seconds",
    "backend",
    "n_gaussian_shells",
    "gaussian_backend",
    "density_fit",
    "energy_kind",
    "energy_hartree",
    "homo_hartree",
    "lumo_hartree",
    "gap_hartree",
    "scf_converged",
    "scf_iterations",
    "n_grid_points",
    "coarse_grid_points",
    "fine_global_xc_grid_points",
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


def parse_systems(value: str) -> list[str]:
    systems = [entry.strip().lower() for entry in value.split(",") if entry.strip()]
    if not systems or any(system not in SYSTEMS for system in systems):
        raise ValueError("--systems must be a non-empty subset of alkane,peg")
    if len(systems) != len(set(systems)):
        raise ValueError("--systems contains duplicates")
    return systems


def load_samples(path: Path, systems: Iterable[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("geometry") != "all_trans_internal_coordinates":
        raise ValueError(f"Unsupported geometry definition in {path}")
    if int(payload.get("min_atoms", -1)) != MIN_SAMPLE_ATOMS:
        raise ValueError(
            f"{path} must set min_atoms={MIN_SAMPLE_ATOMS}"
        )
    if int(payload.get("target_max_atoms", -1)) != TARGET_MAX_ATOMS:
        raise ValueError(
            f"{path} must set target_max_atoms={TARGET_MAX_ATOMS}"
        )
    selected = set(systems)
    samples = []
    seen_ids: set[str] = set()
    seen_structures: set[tuple[str, int]] = set()
    for value in payload.get("samples", []):
        try:
            sample_id = str(value["sample_id"])
            system = str(value["system"])
            monomers = int(value["monomers"])
            natm = int(value["natm"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Malformed sample entry in {path}: {value!r}") from error
        if system not in SYSTEMS:
            raise ValueError(f"Unknown sample system {system!r}")
        if monomers <= 0 or natm != system_atom_count(system, monomers):
            raise ValueError(f"Invalid atom count for sample {sample_id}")
        if natm < MIN_SAMPLE_ATOMS:
            raise ValueError(
                f"Sample {sample_id} has fewer than {MIN_SAMPLE_ATOMS} atoms"
            )
        if sample_id in seen_ids or (system, monomers) in seen_structures:
            raise ValueError(f"Duplicate sample in {path}: {sample_id}")
        seen_ids.add(sample_id)
        seen_structures.add((system, monomers))
        if system in selected:
            samples.append(
                {
                    "sample_id": sample_id,
                    "system": system,
                    "monomers": monomers,
                    "natm": natm,
                }
            )
    if not samples:
        raise ValueError(f"No selected samples in {path}")
    for system in selected:
        system_samples = [sample for sample in samples if sample["system"] == system]
        if not system_samples:
            raise ValueError(f"No {system} samples in {path}")
        system_samples.sort(key=lambda sample: sample["monomers"])
        endpoint = system_samples[-1]
        if endpoint["natm"] <= TARGET_MAX_ATOMS:
            raise ValueError(
                f"{system} samples must end at the first molecule above "
                f"{TARGET_MAX_ATOMS} atoms"
            )
        previous_count = system_atom_count(system, endpoint["monomers"] - 1)
        if previous_count > TARGET_MAX_ATOMS:
            raise ValueError(
                f"{endpoint['sample_id']} is not the first {system} molecule "
                f"above {TARGET_MAX_ATOMS} atoms"
            )
    return payload, samples


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description=(
            "Benchmark DeepHartree and CPU/GPU PySCF on one shared molecular-size "
            "sample manifest from at least 40 atoms through the first molecule "
            "above 1000 atoms."
        )
    )
    value.add_argument("--method", required=True, choices=METHODS)
    value.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    value.add_argument("--systems", default="alkane,peg")
    value.add_argument("--repeats", type=int, default=3)
    value.add_argument("--output", type=Path)
    value.add_argument("--summary-output", type=Path)
    mode = value.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    value.add_argument("--fail-fast", action="store_true")
    value.add_argument(
        "--no-corr",
        "--no_corr",
        dest="no_corr",
        action="store_true",
        help=(
            "hybrid only: disable the level-3 global-XC correction and use "
            "analytic global J plus the level-0 local-Hartree/total-XC matrix"
        ),
    )
    value.add_argument("--basis", default="def2-svp")
    value.add_argument("--xc", default="PBE")
    value.add_argument(
        "--grid-level",
        type=int,
        default=3,
        help=(
            "integration grid level for ad and the four PySCF baselines; "
            "hybrid always uses level 0 for local terms and level 3 for "
            "the global XC term unless --no-corr is set"
        ),
    )
    value.add_argument("--conv-tol", type=float, default=1.0e-9)
    value.add_argument("--max-cycle", type=int, default=100)
    value.add_argument("--threads", type=int, default=32)
    value.add_argument("--auxbasis")
    value.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    value.add_argument(
        "--fixed-parameter-dir", type=Path, default=DEFAULT_FIXED_PARAMETERS
    )
    value.add_argument("--device", default="cuda:0")
    value.add_argument(
        "--ao-block-size",
        type=int,
        default=DEFAULT_AO_BLOCK_SIZE,
        help=(
            "grid points per PaiNN one-shot AO integration block; must be a "
            f"multiple of 256 (default: {DEFAULT_AO_BLOCK_SIZE}); PySCF and "
            "GPU4PySCF baselines retain their library default"
        ),
    )
    value.add_argument(
        "--density-screen-eps",
        "--field-screen-eps",
        dest="density_screen_eps",
        type=float,
        default=DENSITY_SCREEN_EPS,
        help=(
            "absolute per-shell screening threshold for the CUDA Gaussian "
            f"density/gradient kernel (default: {DENSITY_SCREEN_EPS:g})"
        ),
    )
    value.add_argument(
        "--ad-radial-epsilon",
        type=float,
        default=DEFAULT_AD_RADIAL_EPSILON_BOHR,
        help=(
            "ad only: smooth radius sqrt(r^2 + epsilon^2) in Bohr for stable "
            f"third derivatives (default: {DEFAULT_AD_RADIAL_EPSILON_BOHR:g})"
        ),
    )
    value.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_MODEL_CHUNK_SIZE,
        help=(
            f"PaiNN grid points per inference chunk (default: "
            f"{DEFAULT_MODEL_CHUNK_SIZE}); CUDA OOM retries automatically "
            "reduce it."
        ),
    )
    return value


def validate_args(args: argparse.Namespace) -> None:
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if args.grid_level < 0:
        raise ValueError("--grid-level must be non-negative")
    if args.conv_tol <= 0.0 or args.max_cycle <= 0:
        raise ValueError("--conv-tol and --max-cycle must be positive")
    if args.threads <= 0:
        raise ValueError("--threads must be positive")
    if args.chunk_size < 0:
        raise ValueError("--chunk-size must be non-negative")
    if args.ao_block_size < 256 or args.ao_block_size % 256:
        raise ValueError("--ao-block-size must be a positive multiple of 256")
    if args.density_screen_eps <= 0.0:
        raise ValueError("--density-screen-eps must be positive")
    if args.method == "ad" and args.ad_radial_epsilon <= 0.0:
        raise ValueError("--ad-radial-epsilon must be positive for AD")
    if args.no_corr and args.method != "hybrid":
        raise ValueError("--no-corr is supported only with --method hybrid")


def resolve_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    default_stem = (
        "hybrid_no_corr"
        if args.method == "hybrid" and args.no_corr
        else args.method
    )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else (DEFAULT_RESULTS_DIR / f"{default_stem}.csv").resolve()
    )
    if output.suffix.lower() != ".csv":
        raise ValueError("--output must end in .csv")
    summary = (
        args.summary_output.expanduser().resolve()
        if args.summary_output
        else output.with_suffix(".summary.json")
    )
    config = output.with_suffix(".config.json")
    return output, summary, config


def completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.is_file() or not path.stat().st_size:
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(COMMON_FIELDS):
            raise ValueError(f"Cannot resume {path}: incompatible CSV fields")
        keys = [(row["sample_id"], int(row["repeat"])) for row in reader]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Cannot resume {path}: duplicate sample/repeat row")
    return set(keys)


def prepare_output(
    output: Path,
    config_path: Path,
    config: dict[str, Any],
    *,
    resume: bool,
    overwrite: bool,
) -> set[tuple[str, int]]:
    output.parent.mkdir(parents=True, exist_ok=True)
    exists = output.is_file() and output.stat().st_size > 0
    if exists and resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {config_path}")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        runtime_keys = {"chunk_size", "chunk_size_history"}
        previous_identity = {
            key: value for key, value in previous.items() if key not in runtime_keys
        }
        current_identity = {
            key: value for key, value in config.items() if key not in runtime_keys
        }
        if previous_identity != current_identity:
            raise ValueError("Cannot resume because benchmark configuration changed")
        chunk_history = list(previous.get("chunk_size_history", []))
        previous_chunk = previous.get("chunk_size")
        if previous_chunk is not None and previous_chunk not in chunk_history:
            chunk_history.append(previous_chunk)
        current_chunk = config.get("chunk_size")
        if current_chunk is not None and current_chunk not in chunk_history:
            chunk_history.append(current_chunk)
        config["chunk_size_history"] = chunk_history
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        return completed_keys(output)
    if exists and not overwrite:
        raise FileExistsError(f"Output already exists: {output}; use --resume or --overwrite")
    with output.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=COMMON_FIELDS).writeheader()
        handle.flush()
        os.fsync(handle.fileno())
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return set()


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=COMMON_FIELDS).writerow(record)
        handle.flush()
        os.fsync(handle.fileno())


def blank_record(method: str, sample: dict[str, Any], repeat: int) -> dict[str, Any]:
    return {
        "benchmark": method,
        "sample_id": sample["sample_id"],
        "geometry": "all_trans_internal_coordinates",
        "system": sample["system"],
        "monomers": sample["monomers"],
        "natm": sample["natm"],
        "nao": "",
        "repeat": repeat,
        "status": "error",
        "wall_seconds": "",
        "grid_seconds": "",
        "density_inference_seconds": "",
        "dm_construction_seconds": "",
        "analytic_global_j_seconds": "",
        "fine_global_xc_seconds": "",
        "backend": "",
        "n_gaussian_shells": "",
        "gaussian_backend": "",
        "density_fit": "",
        "energy_kind": "",
        "energy_hartree": "",
        "homo_hartree": "",
        "lumo_hartree": "",
        "gap_hartree": "",
        "scf_converged": "",
        "scf_iterations": "",
        "n_grid_points": "",
        "coarse_grid_points": "",
        "fine_global_xc_grid_points": "",
        "dm_electron_count": "",
        "error": "",
    }


def pending_points(
    samples: Iterable[dict[str, Any]],
    repeats: int,
    completed: set[tuple[str, int]],
) -> Iterable[tuple[dict[str, Any], int]]:
    for sample in samples:
        for repeat in range(1, repeats + 1):
            if (sample["sample_id"], repeat) not in completed:
                yield sample, repeat


def track_scf_cycles(mf: Any) -> None:
    mf._scaling_cycles = 0
    previous = getattr(mf, "callback", None)

    def callback(environment: dict[str, Any]) -> None:
        cycle = environment.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            mf._scaling_cycles = max(mf._scaling_cycles, int(cycle) + 1)
        else:
            mf._scaling_cycles += 1
        if previous is not None:
            previous(environment)

    mf.callback = callback


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def synchronize_gpu() -> None:
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()


def activate_cupy_device(value: str) -> None:
    import cupy as cp

    if value == "cuda":
        index = 0
    elif value.startswith("cuda:"):
        try:
            index = int(value.split(":", 1)[1])
        except ValueError as error:
            raise ValueError(f"Invalid CUDA device: {value!r}") from error
    else:
        raise ValueError(f"GPU methods require --device cuda or cuda:N, got {value!r}")
    cp.cuda.Device(index).use()


def clear_gpu_memory() -> None:
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def make_gpu_grid(mol: Any, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Build the model integration grid with GPU4PySCF's GPU backend."""
    import cupy as cp
    from gpu4pyscf.dft import Grids

    grids = Grids(mol)
    grids.level = level
    grids.build()
    coords = cp.asnumpy(grids.coords).astype(np.float64, copy=False)
    weights = cp.asnumpy(grids.weights).astype(np.float64, copy=False)
    return coords, weights


def build_gaussian_auxmol(
    mol: Any, gaussian_evaluator: Any
) -> tuple[Any, np.ndarray]:
    """Represent each normalized model Gaussian as an auxiliary s function."""
    from pyscf import gto

    atom_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    distances = np.linalg.norm(
        gaussian_evaluator.centers[:, None, :] - atom_coords[None, :, :],
        axis=2,
    )
    shell_atoms = np.argmin(distances, axis=1)
    if np.max(np.min(distances, axis=1), initial=0.0) > 1.0e-8:
        raise ValueError("A model Gaussian is not centered on a molecule atom")

    atoms: list[tuple[str, tuple[float, float, float]]] = []
    basis: dict[str, list[list[Any]]] = {}
    coefficients: list[float] = []
    expected_exponents: list[float] = []
    for atom_index, coordinate in enumerate(atom_coords):
        label = f"ghost:H{atom_index}"
        atoms.append((label, tuple(coordinate)))
        shells: list[list[Any]] = []
        for shell_index in np.flatnonzero(shell_atoms == atom_index):
            alpha = float(gaussian_evaluator.sigmas[shell_index] ** -2)
            charge = float(gaussian_evaluator.charges[shell_index])
            shells.append([0, [alpha, 1.0]])
            coefficients.append(charge * (alpha / (2.0 * math.pi)) ** 0.75)
            expected_exponents.append(alpha)
        basis[label] = shells

    auxmol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=0,
        spin=0,
        verbose=0,
    )
    actual_exponents = np.asarray(
        [auxmol.bas_exp(index)[0] for index in range(auxmol.nbas)]
    )
    if auxmol.nao != len(coefficients) or not np.array_equal(
        actual_exponents, np.asarray(expected_exponents)
    ):
        raise RuntimeError("Auxiliary Gaussian shell ordering changed")
    return auxmol, np.asarray(coefficients, dtype=np.float64)


def build_analytic_global_j(
    mol: Any, gaussian_evaluator: Any
) -> tuple[np.ndarray, float]:
    """Contract GPU three-center integrals with the model Gaussian density."""
    import cupy as cp
    from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec

    started = time.perf_counter()
    auxmol, coefficients = build_gaussian_auxmol(mol, gaussian_evaluator)
    matrix_gpu = contract_int3c2e_auxvec(
        mol, auxmol, cp.asarray(coefficients)
    )
    synchronize_gpu()
    matrix = cp.asnumpy(matrix_gpu)
    return matrix, time.perf_counter() - started


def build_one_shot_density_matrix_streaming(
    mol: Any,
    grid_coords: np.ndarray,
    grid_weights: np.ndarray,
    field_evaluator: Any,
    chunk_size: int,
    xc: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build the fully numerical AD one-shot density matrix."""
    import cupy as cp
    import torch
    from pyscf import scf
    from gpu4pyscf.dft import Grids
    from gpu4pyscf.dft.numint import NumInt, _scale_ao, add_sparse
    from gpu4pyscf.lib.cupy_helper import eigh, transpose_sum

    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)

    # Model inference and AO integration deliberately use independent block
    # sizes.  Fields are produced in the requested model chunks on the GPU and
    # retained as ordinary CPU arrays; the complete fields never reside in
    # CUDA or GPU shared memory.  GPU4PySCF subsequently consumes them in its
    # fixed 4096-point AO blocks.
    number_grids = len(grid_coords)
    density = np.empty(number_grids, dtype=np.float64)
    density_gradient = np.empty((number_grids, 3), dtype=np.float64)
    hartree_potential = np.empty(number_grids, dtype=np.float64)
    field_started = time.perf_counter()
    for start in range(0, number_grids, chunk_size):
        stop = min(start + chunk_size, number_grids)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(field_evaluator.device)
        if free_bytes < MIN_FIELD_FREE_BYTES:
            raise RuntimeError(
                "Insufficient dedicated CUDA memory before field chunk: "
                f"{free_bytes / 1024**2:.0f} MiB free; "
                f"{MIN_FIELD_FREE_BYTES / 1024**2:.0f} MiB required"
            )
        block_values = field_evaluator.evaluate(
            grid_coords[start:stop], chunk_size
        )
        density[start:stop] = block_values[0]
        density_gradient[start:stop] = block_values[1]
        hartree_potential[start:stop] = block_values[2]
    torch.cuda.synchronize(field_evaluator.device)
    field_seconds = time.perf_counter() - field_started
    torch.cuda.empty_cache()

    grids = Grids(mol)
    grids.coords = cp.asarray(grid_coords)
    grids.weights = cp.asarray(grid_weights)
    numerical_integration = NumInt().build(mol, grids)
    xctype = numerical_integration._xc_type(xc).upper()
    if xctype != "GGA":
        raise ValueError(f"Only GGA functionals are supported, got {xc!r}")

    optimizer = numerical_integration.gdftopt
    sorted_molecule = optimizer._sorted_mol
    sorted_nao = sorted_molecule.nao
    temporary_buffer = cp.empty(sorted_nao * sorted_nao, dtype=cp.float64)
    potential_matrix = cp.zeros((sorted_nao, sorted_nao), dtype=cp.float64)
    ao_buffer = None
    start = stop = 0
    for ao_mask, indices, weights, coords in numerical_integration.block_loop(
        sorted_molecule,
        grids,
        sorted_nao,
        1,
        max_memory=None,
        strict_grid_order=True,
    ):
        del coords
        start, stop = stop, stop + ao_mask.shape[-1]
        if len(indices) == 0:
            continue
        rho_gpu = cp.empty((4, stop - start), dtype=cp.float64)
        rho_gpu[0] = cp.asarray(density[start:stop])
        rho_gpu[1:4] = cp.asarray(density_gradient[start:stop]).T
        _, effective_potential = numerical_integration.eval_xc_eff(
            xc, rho_gpu, deriv=1, xctype=xctype
        )[:2]
        effective_potential = cp.asarray(effective_potential, order="C")
        effective_potential[0] += cp.asarray(hartree_potential[start:stop])
        weighted_potential = effective_potential * weights
        weighted_potential[0] *= 0.5

        subset_nao = len(indices)
        temporary = cp.ndarray(
            (subset_nao, subset_nao), memptr=temporary_buffer.data
        )
        weighted_ao = _scale_ao(
            ao_mask, weighted_potential, out=ao_buffer
        )
        add_sparse(
            potential_matrix,
            ao_mask[0].dot(weighted_ao.T, out=temporary),
            indices,
        )
        del (
            rho_gpu,
            effective_potential,
            weighted_potential,
            weighted_ao,
        )

    del density, density_gradient, hartree_potential

    potential_matrix = optimizer.unsort_orbitals(
        potential_matrix, axis=[0, 1]
    )
    transpose_sum(potential_matrix)
    orbital_energies_gpu, coefficients_gpu = eigh(
        cp.asarray(hcore) + potential_matrix,
        cp.asarray(overlap),
    )
    occupied = coefficients_gpu[:, : mol.nelectron // 2]
    density_matrix_gpu = 2.0 * occupied.dot(occupied.T)
    orbital_energies = orbital_energies_gpu.get()
    density_matrix = density_matrix_gpu.get()
    return (
        0.5 * (density_matrix + density_matrix.T),
        np.asarray(orbital_energies, dtype=np.float64),
        field_seconds,
    )


def _integrate_effective_matrix_blocks(
    mol: Any,
    grid_coords: np.ndarray,
    grid_weights: np.ndarray,
    xc: str,
    field_provider: Any,
    subtract_provider: Any | None = None,
    *,
    measure_provider: bool = False,
) -> tuple[np.ndarray, float]:
    """Integrate blockwise J+Vxc fields and an optional XC subtraction."""
    import cupy as cp
    from gpu4pyscf.dft import Grids
    from gpu4pyscf.dft.numint import NumInt, _scale_ao, add_sparse
    from gpu4pyscf.lib.cupy_helper import transpose_sum

    grids = Grids(mol)
    grids.coords = cp.asarray(grid_coords)
    grids.weights = cp.asarray(grid_weights)
    numerical_integration = NumInt().build(mol, grids)
    xctype = numerical_integration._xc_type(xc).upper()
    if xctype != "GGA":
        raise ValueError(f"Only GGA functionals are supported, got {xc!r}")

    optimizer = numerical_integration.gdftopt
    sorted_molecule = optimizer._sorted_mol
    sorted_nao = sorted_molecule.nao
    temporary_buffer = cp.empty(sorted_nao * sorted_nao, dtype=cp.float64)
    potential_matrix = cp.zeros((sorted_nao, sorted_nao), dtype=cp.float64)
    ao_buffer = None
    provider_seconds = 0.0
    start = stop = 0

    def effective(fields: tuple[Any, Any, Any]) -> Any:
        density, density_gradient, hartree_potential = fields
        rho_gpu = cp.empty((4, len(density)), dtype=cp.float64)
        rho_gpu[0] = cp.asarray(density)
        rho_gpu[1:4] = cp.asarray(density_gradient).T
        _, values = numerical_integration.eval_xc_eff(
            xc, rho_gpu, deriv=1, xctype=xctype
        )[:2]
        values = cp.asarray(values, order="C")
        values[0] += cp.asarray(hartree_potential)
        return values

    for ao_mask, indices, weights, coords in numerical_integration.block_loop(
        sorted_molecule,
        grids,
        sorted_nao,
        1,
        max_memory=None,
        strict_grid_order=True,
    ):
        start, stop = stop, stop + ao_mask.shape[-1]
        provider_started = time.perf_counter()
        block_fields = field_provider(start, stop, coords)
        subtract_fields = (
            subtract_provider(start, stop, coords)
            if subtract_provider is not None
            else None
        )
        if measure_provider:
            provider_seconds += time.perf_counter() - provider_started
        if len(indices) == 0:
            continue

        effective_potential = effective(block_fields)
        if subtract_fields is not None:
            effective_potential -= effective(subtract_fields)
        weighted_potential = effective_potential * weights
        weighted_potential[0] *= 0.5
        subset_nao = len(indices)
        temporary = cp.ndarray(
            (subset_nao, subset_nao), memptr=temporary_buffer.data
        )
        weighted_ao = _scale_ao(
            ao_mask, weighted_potential, out=ao_buffer
        )
        add_sparse(
            potential_matrix,
            ao_mask[0].dot(weighted_ao.T, out=temporary),
            indices,
        )
        del effective_potential, weighted_potential, weighted_ao

    potential_matrix = optimizer.unsort_orbitals(
        potential_matrix, axis=[0, 1]
    )
    transpose_sum(potential_matrix)
    synchronize_gpu()
    return cp.asnumpy(potential_matrix), provider_seconds


def build_hybrid_density_matrix_multilevel(
    mol: Any,
    coarse_grid_coords: np.ndarray,
    coarse_grid_weights: np.ndarray,
    fine_grid_coords: np.ndarray,
    fine_grid_weights: np.ndarray,
    field_evaluator: Any,
    chunk_size: int,
    xc: str,
    analytic_global_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build the new level-0/local plus level-3/global-XC one-shot DM.

    V_eff = J_G^analytic + J_l^0 + V_xc^3[rho_G]
            + V_xc^0[rho_G + rho_l] - V_xc^0[rho_G].
    """
    import cupy as cp
    import torch
    from pyscf import scf
    from gpu4pyscf.lib.cupy_helper import eigh

    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    number_coarse = len(coarse_grid_coords)
    total_density = np.empty(number_coarse, dtype=np.float64)
    total_gradient = np.empty((number_coarse, 3), dtype=np.float64)
    local_hartree = np.empty(number_coarse, dtype=np.float64)
    global_density = np.empty(number_coarse, dtype=np.float64)
    global_gradient = np.empty((number_coarse, 3), dtype=np.float64)

    field_started = time.perf_counter()
    for start in range(0, number_coarse, chunk_size):
        stop = min(start + chunk_size, number_coarse)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(field_evaluator.device)
        if free_bytes < MIN_FIELD_FREE_BYTES:
            raise RuntimeError(
                "Insufficient dedicated CUDA memory before field chunk: "
                f"{free_bytes / 1024**2:.0f} MiB free; "
                f"{MIN_FIELD_FREE_BYTES / 1024**2:.0f} MiB required"
            )
        local_values = field_evaluator.evaluate_local(
            coarse_grid_coords[start:stop], chunk_size
        )
        global_values = (
            field_evaluator.gaussian_evaluator.evaluate_density_gradient(
                coarse_grid_coords[start:stop]
            )
        )
        global_density[start:stop] = global_values[0]
        global_gradient[start:stop] = global_values[1]
        total_density[start:stop] = local_values[0] + global_values[0]
        total_gradient[start:stop] = local_values[1] + global_values[1]
        local_hartree[start:stop] = local_values[2]
    torch.cuda.synchronize(field_evaluator.device)
    coarse_field_seconds = time.perf_counter() - field_started
    torch.cuda.empty_cache()

    zero_coarse_hartree = np.zeros(number_coarse, dtype=np.float64)

    def coarse_total_provider(
        start: int, stop: int, _device_coords: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            total_density[start:stop],
            total_gradient[start:stop],
            local_hartree[start:stop],
        )

    def coarse_global_provider(
        start: int, stop: int, _device_coords: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            global_density[start:stop],
            global_gradient[start:stop],
            zero_coarse_hartree[start:stop],
        )

    coarse_correction, _ = _integrate_effective_matrix_blocks(
        mol,
        coarse_grid_coords,
        coarse_grid_weights,
        xc,
        coarse_total_provider,
        coarse_global_provider,
    )
    del (
        total_density,
        total_gradient,
        local_hartree,
        global_density,
        global_gradient,
        zero_coarse_hartree,
    )
    gc.collect()

    def fine_global_provider(
        start: int, stop: int, device_coords: Any
    ) -> tuple[Any, Any, Any]:
        density, gradient = (
            field_evaluator.gaussian_evaluator.evaluate_density_gradient_gpu(
                fine_grid_coords[start:stop], device_coords=device_coords
            )
        )
        return density, gradient, cp.zeros(stop - start, dtype=cp.float64)

    fine_started = time.perf_counter()
    fine_global_xc, fine_field_seconds = _integrate_effective_matrix_blocks(
        mol,
        fine_grid_coords,
        fine_grid_weights,
        xc,
        fine_global_provider,
        measure_provider=True,
    )
    fine_global_xc_seconds = time.perf_counter() - fine_started

    potential_matrix = cp.asarray(
        analytic_global_j + coarse_correction + fine_global_xc
    )
    orbital_energies_gpu, coefficients_gpu = eigh(
        cp.asarray(hcore) + potential_matrix,
        cp.asarray(overlap),
    )
    occupied = coefficients_gpu[:, : mol.nelectron // 2]
    density_matrix_gpu = 2.0 * occupied.dot(occupied.T)
    orbital_energies = orbital_energies_gpu.get()
    density_matrix = density_matrix_gpu.get()
    synchronize_gpu()
    return (
        0.5 * (density_matrix + density_matrix.T),
        np.asarray(orbital_energies, dtype=np.float64),
        coarse_field_seconds + fine_field_seconds,
        fine_global_xc_seconds,
    )


def build_hybrid_density_matrix_no_correction(
    mol: Any,
    coarse_grid_coords: np.ndarray,
    coarse_grid_weights: np.ndarray,
    field_evaluator: Any,
    chunk_size: int,
    xc: str,
    analytic_global_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build analytic global J plus level-0 local-Hartree/total-XC DM.

    V_eff = J_G^analytic + J_l^0 + V_xc^0[rho_G + rho_l].
    """
    import cupy as cp
    import torch
    from pyscf import scf
    from gpu4pyscf.lib.cupy_helper import eigh

    hcore = np.asarray(scf.hf.get_hcore(mol), dtype=np.float64)
    overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    number_coarse = len(coarse_grid_coords)
    total_density = np.empty(number_coarse, dtype=np.float64)
    total_gradient = np.empty((number_coarse, 3), dtype=np.float64)
    local_hartree = np.empty(number_coarse, dtype=np.float64)

    field_started = time.perf_counter()
    for start in range(0, number_coarse, chunk_size):
        stop = min(start + chunk_size, number_coarse)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(field_evaluator.device)
        if free_bytes < MIN_FIELD_FREE_BYTES:
            raise RuntimeError(
                "Insufficient dedicated CUDA memory before field chunk: "
                f"{free_bytes / 1024**2:.0f} MiB free; "
                f"{MIN_FIELD_FREE_BYTES / 1024**2:.0f} MiB required"
            )
        local_values = field_evaluator.evaluate_local(
            coarse_grid_coords[start:stop], chunk_size
        )
        global_density, global_gradient = (
            field_evaluator.gaussian_evaluator.evaluate_density_gradient(
                coarse_grid_coords[start:stop]
            )
        )
        total_density[start:stop] = local_values[0] + global_density
        total_gradient[start:stop] = local_values[1] + global_gradient
        local_hartree[start:stop] = local_values[2]
    torch.cuda.synchronize(field_evaluator.device)
    field_seconds = time.perf_counter() - field_started
    torch.cuda.empty_cache()

    def coarse_total_provider(
        start: int, stop: int, _device_coords: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            total_density[start:stop],
            total_gradient[start:stop],
            local_hartree[start:stop],
        )

    coarse_matrix, _ = _integrate_effective_matrix_blocks(
        mol,
        coarse_grid_coords,
        coarse_grid_weights,
        xc,
        coarse_total_provider,
    )
    potential_matrix = cp.asarray(analytic_global_j + coarse_matrix)
    orbital_energies_gpu, coefficients_gpu = eigh(
        cp.asarray(hcore) + potential_matrix,
        cp.asarray(overlap),
    )
    occupied = coefficients_gpu[:, : mol.nelectron // 2]
    density_matrix_gpu = 2.0 * occupied.dot(occupied.T)
    orbital_energies = orbital_energies_gpu.get()
    density_matrix = density_matrix_gpu.get()
    synchronize_gpu()
    return (
        0.5 * (density_matrix + density_matrix.T),
        np.asarray(orbital_energies, dtype=np.float64),
        field_seconds,
    )


def run_pyscf(
    args: argparse.Namespace,
    samples: list[dict[str, Any]],
    completed: set[tuple[str, int]],
    output: Path,
) -> None:
    from pyscf import dft, gto, lib

    gpu = args.method.startswith("pyscf-gpu")
    density_fit = args.method.endswith("-df")
    lib.num_threads(args.threads)
    if gpu:
        try:
            from gpu4pyscf.dft import rks as gpu_rks
            import cupy  # noqa: F401
        except ImportError as error:
            raise ImportError("pyscf-gpu methods require GPU4PySCF and CuPy") from error
        activate_cupy_device(args.device)

    for sample, repeat in pending_points(samples, args.repeats, completed):
        record = blank_record(args.method, sample, repeat)
        record["backend"] = "gpu4pyscf" if gpu else "pyscf"
        record["density_fit"] = str(density_fit)
        try:
            atoms = system_atoms(sample["system"], sample["monomers"])
            mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", verbose=0)
            if mol.natm != sample["natm"]:
                raise ValueError(f"Geometry atom count mismatch for {sample['sample_id']}")
            if gpu:
                mf = gpu_rks.RKS(mol, xc=args.xc)
            else:
                mf = dft.RKS(mol, xc=args.xc)
            if density_fit:
                mf = (
                    mf.density_fit(auxbasis=args.auxbasis)
                    if args.auxbasis
                    else mf.density_fit()
                )
            mf.init_guess = "minao"
            mf.grids.level = args.grid_level
            mf.conv_tol = args.conv_tol
            mf.max_cycle = args.max_cycle
            track_scf_cycles(mf)
            if gpu:
                synchronize_gpu()
            started = time.perf_counter()
            energy = mf.kernel()
            if gpu:
                synchronize_gpu()
            elapsed = time.perf_counter() - started
            orbital_energies = to_numpy(mf.mo_energy).astype(np.float64)
            nocc = mol.nelectron // 2
            homo = float(orbital_energies[nocc - 1])
            lumo = float(orbital_energies[nocc])
            energy_value = float(to_numpy(energy))
            record.update(
                {
                    "nao": mol.nao_nr(),
                    "status": "ok" if mf.converged else "unconverged",
                    "wall_seconds": f"{elapsed:.8f}",
                    "energy_kind": "converged_dft_total",
                    "energy_hartree": f"{energy_value:.16g}",
                    "homo_hartree": f"{homo:.16g}",
                    "lumo_hartree": f"{lumo:.16g}",
                    "gap_hartree": f"{lumo - homo:.16g}",
                    "scf_converged": str(bool(mf.converged)),
                    "scf_iterations": int(getattr(mf, "_scaling_cycles", 0)),
                    "n_grid_points": len(mf.grids.coords),
                }
            )
            print(
                f"{args.method} {sample['sample_id']} repeat={repeat}: "
                f"{elapsed:.2f}s, converged={mf.converged}",
                flush=True,
            )
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")
            print(
                f"ERROR {args.method} {sample['sample_id']} repeat={repeat}: "
                f"{record['error']}",
                flush=True,
            )
            append_record(output, record)
            if args.fail_fast:
                raise
            continue
        finally:
            if gpu:
                clear_gpu_memory()
            gc.collect()
        append_record(output, record)


def run_model(
    args: argparse.Namespace,
    samples: list[dict[str, Any]],
    completed: set[tuple[str, int]],
    output: Path,
) -> None:
    import cupy as cp
    import torch
    from pyscf import __config__ as pyscf_config, gto

    # GPU4PySCF reads this global when gpu4pyscf.dft.numint is first imported.
    pyscf_config.min_grid_blksize = args.ao_block_size

    from model_fields import (
        FieldEvaluator,
        load_fixed_parameters,
        load_model,
        resolve_device,
    )

    device = resolve_device(args.device)
    if device.type != "cuda":
        raise RuntimeError("PaiNN scaling requires a CUDA device")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(GPU_POOL_FRACTION, device)
    activate_cupy_device(str(device))
    cp.get_default_memory_pool().set_limit(fraction=GPU_POOL_FRACTION)
    fixed_parameters = load_fixed_parameters(args.fixed_parameter_dir)
    load_started = time.perf_counter()
    model = load_model(args.checkpoint, fixed_parameters, device)
    print(
        f"Loaded QM9 PaiNN checkpoint in {time.perf_counter() - load_started:.2f}s; "
        "Gaussian density=atom-grouped CUDA; "
        + (
            "AD Coulomb=CUDA through 400 shells, then FMM3D"
            if args.method == "ad"
            else "global J=analytic GPU4PySCF"
        ),
        flush=True,
    )
    derivative = "ad" if args.method == "ad" else "hybrid7"
    hybrid_method = args.method == "hybrid"
    chunk_size = args.chunk_size or DEFAULT_MODEL_CHUNK_SIZE

    for sample, repeat in pending_points(samples, args.repeats, completed):
        record = blank_record(args.method, sample, repeat)
        record["backend"] = str(device)
        record["density_fit"] = "not_applicable"
        pipeline_started: float | None = None
        try:
            atoms = system_atoms(sample["system"], sample["monomers"])
            mol = gto.M(atom=atoms, basis=args.basis, unit="Angstrom", verbose=0)
            if mol.natm != sample["natm"]:
                raise ValueError(f"Geometry atom count mismatch for {sample['sample_id']}")
            record["nao"] = mol.nao_nr()
            torch.cuda.synchronize(device)
            pipeline_started = time.perf_counter()

            grid_started = time.perf_counter()
            if hybrid_method:
                grid_coords, grid_weights = make_gpu_grid(
                    mol, HYBRID_COARSE_GRID_LEVEL
                )
                record["coarse_grid_points"] = len(grid_coords)
                if args.no_corr:
                    fine_grid_coords = fine_grid_weights = None
                    record["fine_global_xc_grid_points"] = 0
                    record["n_grid_points"] = len(grid_coords)
                else:
                    fine_grid_coords, fine_grid_weights = make_gpu_grid(
                        mol, HYBRID_GLOBAL_XC_GRID_LEVEL
                    )
                    record["fine_global_xc_grid_points"] = len(fine_grid_coords)
                    record["n_grid_points"] = (
                        len(grid_coords) + len(fine_grid_coords)
                    )
            else:
                grid_coords, grid_weights = make_gpu_grid(mol, args.grid_level)
                fine_grid_coords = fine_grid_weights = None
                record["n_grid_points"] = len(grid_coords)
            grid_seconds = time.perf_counter() - grid_started
            record["grid_seconds"] = f"{grid_seconds:.8f}"
            clear_gpu_memory()

            encoding_started = time.perf_counter()
            field_evaluator = FieldEvaluator(
                model, mol, derivative, device, HYBRID7_STEP_BOHR,
                args.density_screen_eps, args.ad_radial_epsilon,
            )
            gaussian_evaluator = field_evaluator.gaussian_evaluator
            shell_count = len(gaussian_evaluator.charges)
            record["n_gaussian_shells"] = shell_count
            record["gaussian_backend"] = (
                "analytic_j_cuda_grouped_screened_density"
                if hybrid_method
                else "fmm3d_point_plus_cuda_screened_erfc"
                if gaussian_evaluator.uses_fmm
                else "cuda_grouped_direct_coulomb_screened_density"
            )
            torch.cuda.synchronize(device)
            encoding_seconds = time.perf_counter() - encoding_started

            dm_started = time.perf_counter()
            analytic_global_j = None
            analytic_j_seconds = 0.0
            if hybrid_method:
                analytic_global_j, analytic_j_seconds = build_analytic_global_j(
                    mol, field_evaluator.gaussian_evaluator
                )
            record["analytic_global_j_seconds"] = (
                f"{analytic_j_seconds:.8f}" if hybrid_method else ""
            )
            fine_global_xc_seconds = 0.0
            if hybrid_method:
                if args.no_corr:
                    (
                        density_matrix,
                        orbital_energies,
                        streamed_field_seconds,
                    ) = build_hybrid_density_matrix_no_correction(
                        mol,
                        grid_coords,
                        grid_weights,
                        field_evaluator,
                        chunk_size,
                        args.xc,
                        analytic_global_j,
                    )
                    record["fine_global_xc_seconds"] = "0.00000000"
                else:
                    if fine_grid_coords is None or fine_grid_weights is None:
                        raise RuntimeError("Hybrid fine grid was not constructed")
                    (
                        density_matrix,
                        orbital_energies,
                        streamed_field_seconds,
                        fine_global_xc_seconds,
                    ) = build_hybrid_density_matrix_multilevel(
                        mol,
                        grid_coords,
                        grid_weights,
                        fine_grid_coords,
                        fine_grid_weights,
                        field_evaluator,
                        chunk_size,
                        args.xc,
                        analytic_global_j,
                    )
                    record["fine_global_xc_seconds"] = (
                        f"{fine_global_xc_seconds:.8f}"
                    )
            else:
                (
                    density_matrix,
                    orbital_energies,
                    streamed_field_seconds,
                ) = build_one_shot_density_matrix_streaming(
                    mol,
                    grid_coords,
                    grid_weights,
                    field_evaluator,
                    chunk_size,
                    args.xc,
                )
            torch.cuda.synchronize(device)
            streamed_total_seconds = time.perf_counter() - dm_started
            density_seconds = encoding_seconds + streamed_field_seconds
            dm_seconds = streamed_total_seconds - streamed_field_seconds
            record["density_inference_seconds"] = f"{density_seconds:.8f}"
            record["dm_construction_seconds"] = f"{dm_seconds:.8f}"
            elapsed = time.perf_counter() - pipeline_started
            overlap = np.asarray(mol.intor_symmetric("int1e_ovlp"))
            electron_count = float(
                np.einsum("ij,ji->", density_matrix, overlap).real
            )
            nocc = mol.nelectron // 2
            homo = float(orbital_energies[nocc - 1])
            lumo = float(orbital_energies[nocc])
            record.update(
                {
                    "status": "ok",
                    "wall_seconds": f"{elapsed:.8f}",
                    "energy_kind": "one_shot_model_dm_frontier_orbitals",
                    "homo_hartree": f"{homo:.16g}",
                    "lumo_hartree": f"{lumo:.16g}",
                    "gap_hartree": f"{lumo - homo:.16g}",
                    "dm_electron_count": f"{electron_count:.12g}",
                }
            )
            global_xc_detail = (
                f"global-XC={fine_global_xc_seconds:.2f}s, "
                if hybrid_method and not args.no_corr
                else ""
            )
            print(
                f"{args.method} {sample['sample_id']} repeat={repeat}: "
                f"density={density_seconds:.2f}s, DM={dm_seconds:.2f}s, "
                f"{global_xc_detail}total={elapsed:.2f}s",
                flush=True,
            )
        except Exception as error:
            if pipeline_started is not None:
                record["wall_seconds"] = f"{time.perf_counter() - pipeline_started:.8f}"
            record["error"] = f"{type(error).__name__}: {error}".replace("\n", " ")
            print(
                f"ERROR {args.method} {sample['sample_id']} repeat={repeat}: "
                f"{record['error']}",
                flush=True,
            )
            append_record(output, record)
            if args.fail_fast:
                raise
            continue
        finally:
            torch.cuda.empty_cache()
            clear_gpu_memory()
            gc.collect()
        append_record(output, record)


def write_summary(
    output: Path,
    summary_path: Path,
    *,
    method: str,
    config: dict[str, Any],
    expected_runs: int,
) -> None:
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["sample_id"], int(row["natm"]), row["status"])].append(row)
    aggregates = []
    timing_fields = (
        "wall_seconds",
        "grid_seconds",
        "density_inference_seconds",
        "dm_construction_seconds",
        "analytic_global_j_seconds",
        "fine_global_xc_seconds",
    )
    for (sample_id, natm, status), members in sorted(groups.items()):
        aggregate: dict[str, Any] = {
            "sample_id": sample_id,
            "system": members[0]["system"],
            "monomers": int(members[0]["monomers"]),
            "natm": natm,
            "status": status,
            "n_runs": len(members),
        }
        for field in timing_fields:
            values = [float(member[field]) for member in members if member[field]]
            stem = field.removesuffix("_seconds")
            aggregate[f"mean_{stem}_seconds"] = (
                float(np.mean(values)) if values else None
            )
            aggregate[f"std_{stem}_seconds"] = (
                float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0 if values else None
            )
        aggregates.append(aggregate)
    payload = {
        "method": method,
        "config": config,
        "per_run_results": str(output),
        "expected_runs": expected_runs,
        "completed_rows": len(rows),
        "complete": len(rows) == expected_runs,
        "n_success": sum(row["status"] == "ok" for row in rows),
        "n_unconverged": sum(row["status"] == "unconverged" for row in rows),
        "n_errors": sum(row["status"] == "error" for row in rows),
        "aggregates": aggregates,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    systems = parse_systems(args.systems)
    args.samples = args.samples.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.fixed_parameter_dir = args.fixed_parameter_dir.expanduser().resolve()
    model_method = args.method in MODEL_METHODS
    required_paths = [("samples", args.samples)]
    if model_method:
        required_paths.extend(
            (
                ("checkpoint", args.checkpoint),
                ("fixed-parameter-dir", args.fixed_parameter_dir),
            )
        )
    for name, path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}: {path}")
    _manifest, samples = load_samples(args.samples, systems)
    output, summary, config_path = resolve_output_paths(args)
    density_fit = (
        args.method.endswith("-df") if args.method in PYSCF_METHODS else None
    )
    effective_chunk_size = None
    if model_method:
        effective_chunk_size = args.chunk_size or DEFAULT_MODEL_CHUNK_SIZE
    config = {
        "schema_version": 8,
        "method": args.method,
        "systems": systems,
        "samples": str(args.samples),
        "samples_sha256": file_sha256(args.samples),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "repeats": args.repeats,
        "min_sample_atoms": MIN_SAMPLE_ATOMS,
        "target_max_atoms": TARGET_MAX_ATOMS,
        "basis": args.basis,
        "xc": args.xc,
        "grid_level": None if args.method == "hybrid" else args.grid_level,
        "coarse_grid_level": (
            HYBRID_COARSE_GRID_LEVEL if args.method == "hybrid" else None
        ),
        "global_xc_grid_level": (
            HYBRID_GLOBAL_XC_GRID_LEVEL
            if args.method == "hybrid" and not args.no_corr
            else None
        ),
        "no_corr": args.no_corr if args.method == "hybrid" else None,
        "model_grid_backend": "gpu4pyscf" if model_method else None,
        "density_fit": density_fit,
        "backend": (
            "painn"
            if model_method
            else "gpu4pyscf" if args.method.startswith("pyscf-gpu") else "pyscf"
        ),
        "checkpoint": str(args.checkpoint) if model_method else None,
        "checkpoint_sha256": file_sha256(args.checkpoint) if model_method else None,
        "fixed_parameter_dir": (
            str(args.fixed_parameter_dir) if model_method else None
        ),
        "fixed_parameter_sha256": (
            {
                path.name: file_sha256(path)
                for path in sorted(
                    args.fixed_parameter_dir.glob("gaussian_params_*.json")
                )
            }
            if model_method
            else None
        ),
        "device": (
            args.device
            if model_method or args.method.startswith("pyscf-gpu")
            else None
        ),
        "hybrid7_step_bohr": (
            HYBRID7_STEP_BOHR if args.method == "hybrid" else None
        ),
        "density_screen_epsilon": (
            args.density_screen_eps if model_method else None
        ),
        "ad_radial_epsilon_bohr": (
            args.ad_radial_epsilon if args.method == "ad" else None
        ),
        "ad_dtype": "float32" if args.method == "ad" else None,
        "ad_cutoff_underflow_guard": (
            True if args.method == "ad" else None
        ),
        "potential_screen_epsilon": 1.0e-9 if model_method else None,
        "fmm_shell_threshold": (
            FMM_SHELL_THRESHOLD if args.method == "ad" else None
        ),
        "fmm_threshold_rule": (
            "n_gaussian_shells > fmm_shell_threshold"
            if args.method == "ad"
            else None
        ),
        "coulomb_backend": (
            "analytic_global_j"
            if args.method == "hybrid"
            else "cuda_direct_at_or_below_400_else_fmm3d_point_plus_cuda_erfc"
            if args.method == "ad"
            else None
        ),
        "analytic_global_j": bool(
            args.method == "hybrid"
        ),
        "hybrid_effective_potential": (
            "J_G^analytic + J_l^0 + V_xc^0[rho_G+rho_l]"
            if args.method == "hybrid" and args.no_corr
            else "J_G^analytic + J_l^0 + V_xc^3[rho_G] + "
            "V_xc^0[rho_G+rho_l] - V_xc^0[rho_G]"
            if args.method == "hybrid"
            else None
        ),
        "gaussian_field_backend": (
            "cuda_atom_grouped_radius_bucketed" if model_method else None
        ),
        "streamed_ao_blocks": bool(model_method),
        "torch_memory_fraction": GPU_POOL_FRACTION if model_method else None,
        "cupy_memory_fraction": GPU_POOL_FRACTION if model_method else None,
        "minimum_field_free_mib": (
            MIN_FIELD_FREE_BYTES // 1024**2 if model_method else None
        ),
        "chunk_size": effective_chunk_size,
        "ao_block_size": (
            args.ao_block_size if model_method else None
        ),
        "threads": args.threads if args.method.startswith("pyscf-") else None,
        "conv_tol": args.conv_tol if args.method.startswith("pyscf-") else None,
        "max_cycle": args.max_cycle if args.method.startswith("pyscf-") else None,
        "auxbasis": args.auxbasis if density_fit else None,
    }
    completed = prepare_output(
        output,
        config_path,
        config,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    print(
        f"Method={args.method}; samples={len(samples)}; repeats={args.repeats}; "
        f"pending={len(samples) * args.repeats - len(completed)}",
        flush=True,
    )
    if model_method:
        run_model(args, samples, completed, output)
    else:
        run_pyscf(args, samples, completed, output)
    write_summary(
        output,
        summary,
        method=args.method,
        config=config,
        expected_runs=len(samples) * args.repeats,
    )
    print(f"Results: {output}\nSummary: {summary}", flush=True)
