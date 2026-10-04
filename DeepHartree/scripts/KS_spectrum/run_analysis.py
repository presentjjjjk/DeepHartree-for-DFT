#!/usr/bin/env python
"""Reproduce the largest-test-molecule KS-spectrum analysis with new models.

For each dataset, this script selects the largest molecule in the current test
split directly from the raw QM9/VQM24 files, loads the corresponding new
``painn_*_l1`` checkpoint, predicts the density, and constructs the complete
one-shot Kohn--Sham eigensystem. The density-fitted PBE/def2-SVP reference is
recomputed for the two selected molecules, so no HDF5 dataset is required.

The final layout is a two-by-two HOMO/LUMO image plate on the left and two
side-by-side vertical energy spectra on the right.  PyVista/VTK provides
publication-quality isosurfaces and ball-and-stick rendering; matplotlib is
used only for final panel assembly, labels, and spectra.  Complete eigensystems
are also saved as compressed NPZ files and all energy levels are written to CSV.

Example
-------
python run_analysis.py --device cuda --out results

Required plotting dependencies in addition to the training environment are
``matplotlib`` and ``pyvista`` (including VTK and an off-screen Mesa runtime).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from electronic_structure import build_one_shot_density_matrix
from model_fields import (
    load_fixed_parameters,
    load_model,
    predict_fields,
    resolve_device,
)
from raw_data import largest_qm9, largest_vqm24


HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 106.0
PUBLICATION_DPI = 600
SCRIPT_DIR = Path(__file__).resolve().parent
DEEPHARTREE_DIR = SCRIPT_DIR.parents[1]
REPOSITORY_ROOT = DEEPHARTREE_DIR.parent
PROJECTS = {
    "qm9": DEEPHARTREE_DIR / "painn_qm9_l1",
    "vqm24": DEEPHARTREE_DIR / "painn_vqm24_l1",
}
DEFAULT_QM9_ARCHIVE = (
    REPOSITORY_ROOT / "pyscf_dataset" / "qm9" / "raw" / "dsgdb9nsd.xyz.tar.bz2"
)
DEFAULT_VQM24_NPZ = (
    REPOSITORY_ROOT / "pyscf_dataset" / "vqm24" / "raw" / "DFT_uniques.npz"
)

# Keep the spectrum colors consistent with analyze_test_comparison.py and the
# earlier version of this figure.
MODEL_COLOR = "#679394"
REFERENCE_COLOR = "#222222"
POSITIVE_MO_COLOR = "#77DCE8"
NEGATIVE_MO_COLOR = "#FFE08A"

# Jmol-like colors and single-bond covalent radii, sufficient for QM9/VQM24.
ATOM_COLORS = {
    1: "#FAFAFA",
    6: "#707070",
    7: "#4B70C1",
    8: "#E25252",
    9: "#69C77C",
    14: "#D6AA73",
    15: "#E49A3A",
    16: "#DFC84F",
    17: "#73BD79",
    35: "#A45C49",
}
COVALENT_RADII_ANGSTROM = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    14: 1.11,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
}
BALL_RADII_ANGSTROM = {
    1: 0.23,
    6: 0.34,
    7: 0.33,
    8: 0.32,
    9: 0.31,
    14: 0.42,
    15: 0.41,
    16: 0.40,
    17: 0.39,
    35: 0.43,
}


@dataclass
class DomainResult:
    dataset: str
    model_name: str
    dataset_id: str
    checkpoint: str
    record: dict
    molecule: object
    model_dm: np.ndarray
    reference_dm: np.ndarray
    model_energies: np.ndarray
    model_coefficients: np.ndarray
    reference_energies: np.ndarray
    reference_coefficients: np.ndarray

    @property
    def nocc(self) -> int:
        return int(self.molecule.nelectron // 2)


ORBITAL_SELECTOR_PATTERN = re.compile(r"^(HOMO|LUMO)([+-]\d+)?$", re.IGNORECASE)


def parse_orbital_selector(value: str) -> str:
    """Parse HOMO/LUMO-relative or one-based absolute orbital selectors."""
    selector = str(value).strip().replace(" ", "").upper()
    if ORBITAL_SELECTOR_PATTERN.fullmatch(selector):
        return selector
    if selector.isdigit() and int(selector) >= 1:
        return selector
    raise argparse.ArgumentTypeError(
        "orbital selector must look like HOMO-10, HOMO, LUMO+10, or a "
        "one-based positive orbital index"
    )


def resolve_orbital_selector(selector: str, result: DomainResult) -> int:
    """Resolve a selector to a zero-based index, clipping at spectrum bounds."""
    number_of_orbitals = len(result.model_energies)
    if selector.isdigit():
        raw_index = int(selector) - 1
    else:
        match = ORBITAL_SELECTOR_PATTERN.fullmatch(selector)
        if match is None:
            raise ValueError(f"Invalid orbital selector: {selector!r}")
        base = result.nocc - 1 if match.group(1).upper() == "HOMO" else result.nocc
        raw_index = base + int(match.group(2) or 0)
    return int(np.clip(raw_index, 0, number_of_orbitals - 1))


def resolve_spectrum_range(
    result: DomainResult, start_selector: str, end_selector: str
) -> tuple[int, int]:
    start = resolve_orbital_selector(start_selector, result)
    end = resolve_orbital_selector(end_selector, result)
    if start > end:
        raise ValueError(
            f"{result.dataset}: spectrum start {start_selector} resolves after "
            f"end {end_selector}"
        )
    return start, end


def configure_matplotlib():
    """Use the same final-deliverable style as analyze_test_comparison.py."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#666666",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "legend.frameon": False,
            "legend.fontsize": 7.4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "axes.unicode_minus": True,
        }
    )
    return plt


def to_numpy(value) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def build_molecule(record: dict):
    from pyscf import gto

    atom = "\n".join(
        f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
        for symbol, xyz in zip(record["symbols"], record["coords"])
    )
    molecule = gto.M(
        atom=atom,
        basis=record["basis"],
        charge=record["charge"],
        spin=record["spin"],
        unit=record["unit"],
        cart=record["cartesian"],
        verbose=0,
    )
    record["nao"] = int(molecule.nao_nr())
    record["nelec"] = int(molecule.nelectron)
    if molecule.spin != 0 or molecule.nelectron % 2:
        raise ValueError(f"{record['dataset_id']} is not closed shell")
    return molecule


def make_grid(molecule) -> tuple[np.ndarray, np.ndarray]:
    from pyscf import dft

    grids = dft.gen_grid.Grids(molecule)
    grids.level = 3
    grids.build()
    return (
        np.asarray(grids.coords, dtype=np.float64),
        np.asarray(grids.weights, dtype=np.float64),
    )


def run_reference_scf(molecule, backend: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the same density-fitted level-3 PBE reference used by the datasets."""
    if backend == "gpu":
        from gpu4pyscf.dft import rks

        mean_field = rks.RKS(molecule).density_fit()
    else:
        from pyscf import dft

        mean_field = dft.RKS(molecule).density_fit()
    mean_field.xc = "PBE"
    mean_field.grids.level = 3
    mean_field.conv_tol = 1.0e-9
    mean_field.max_cycle = 100
    energy = float(mean_field.kernel())
    if not bool(mean_field.converged):
        raise RuntimeError("Reference density-fitted PBE calculation did not converge")
    return (
        np.asarray(to_numpy(mean_field.make_rdm1()), dtype=np.float64),
        np.asarray(to_numpy(mean_field.mo_energy), dtype=np.float64),
        np.asarray(to_numpy(mean_field.mo_coeff), dtype=np.float64),
        energy,
    )


def select_raw_record(dataset: str, args) -> dict:
    project = PROJECTS[dataset]
    split = (
        getattr(args, f"{dataset}_data_split")
        or project / "training_results" / "data_split.json"
    ).expanduser().resolve()
    if dataset == "qm9":
        return largest_qm9(args.qm9_archive, split, args.largest_by)
    return largest_vqm24(args.vqm24_npz, split, args.largest_by)


def evaluate_domain(dataset: str, args) -> DomainResult:
    record = select_raw_record(dataset, args)
    molecule = build_molecule(record)
    print(
        f"{dataset.upper()}: selected {record['dataset_id']} "
        f"(natm={molecule.natm}, nao={molecule.nao_nr()}, nelec={molecule.nelectron})",
        flush=True,
    )

    project = PROJECTS[dataset]
    checkpoint_value = getattr(args, f"{dataset}_checkpoint")
    checkpoint = (
        Path(checkpoint_value)
        if checkpoint_value is not None
        else project / "training_results" / "best_model.pth"
    ).expanduser().resolve()
    fixed_dir = project / "core_density_fitting"
    device = resolve_device(args.device)
    print(f"{dataset.upper()}: loading new checkpoint {checkpoint}", flush=True)
    model = load_model(checkpoint, load_fixed_parameters(fixed_dir), device)
    grid_coords, grid_weights = make_grid(molecule)
    chunk_size = args.painn_grid_chunk_size or 128
    density, gradient, hartree = predict_fields(
        model,
        molecule,
        grid_coords,
        device,
        chunk_size,
    )
    one_shot = build_one_shot_density_matrix(
        molecule,
        grid_coords,
        grid_weights,
        density,
        gradient,
        hartree,
        "PBE",
        args.ao_chunk_size,
    )
    model_dm = np.asarray(one_shot["density_matrix"], dtype=np.float64)
    model_energies = np.asarray(one_shot["orbital_energies"], dtype=np.float64)
    model_coefficients = np.asarray(one_shot["mo_coefficients"], dtype=np.float64)
    del model, density, gradient, hartree, one_shot
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()

    print(
        f"{dataset.upper()}: running density-fitted PBE/def2-SVP reference SCF",
        flush=True,
    )
    reference_dm, reference_energies, reference_coefficients, reference_energy = (
        run_reference_scf(molecule, args.reference_backend)
    )
    record["reference_total_energy"] = reference_energy

    nao = molecule.nao_nr()
    expected_shape = (nao, nao)
    for name, values in (
        ("model density matrix", model_dm),
        ("reference density matrix", reference_dm),
        ("model MO coefficients", model_coefficients),
        ("reference MO coefficients", reference_coefficients),
    ):
        if values.shape != expected_shape:
            raise ValueError(
                f"{record['dataset_id']}: {name} shape={values.shape}, "
                f"expected={expected_shape}"
            )
    if model_energies.shape != (nao,) or reference_energies.shape != (nao,):
        raise ValueError(f"{record['dataset_id']}: incomplete orbital spectrum")

    return DomainResult(
        dataset=dataset,
        model_name="painn_l1",
        dataset_id=record["dataset_id"],
        checkpoint=str(checkpoint),
        record=record,
        molecule=molecule,
        model_dm=model_dm,
        reference_dm=reference_dm,
        model_energies=model_energies,
        model_coefficients=model_coefficients,
        reference_energies=reference_energies,
        reference_coefficients=reference_coefficients,
    )


def principal_frame(atom_coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.mean(atom_coordinates, axis=0)
    centered = atom_coordinates - center
    if len(atom_coordinates) < 2:
        return center, np.eye(3)
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    rotation = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    return center, rotation


def evaluate_frontier_orbitals(
    result: DomainResult,
    source: str,
    points_per_axis: int,
    padding_angstrom: float,
    ao_chunk_size: int,
):
    from pyscf.dft import numint

    molecule = result.molecule
    atom_coordinates = np.asarray(molecule.atom_coords(), dtype=np.float64)
    padding_bohr = padding_angstrom / BOHR_TO_ANGSTROM
    lower = atom_coordinates.min(axis=0) - padding_bohr
    upper = atom_coordinates.max(axis=0) + padding_bohr
    axes = [np.linspace(lower[axis], upper[axis], points_per_axis) for axis in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    coefficients = (
        result.model_coefficients
        if source == "model"
        else result.reference_coefficients
    )
    indices = (result.nocc - 1, result.nocc)
    selected_coefficients = coefficients[:, indices]
    values = np.empty((len(grid), 2), dtype=np.float64)
    for start in range(0, len(grid), ao_chunk_size):
        stop = min(start + ao_chunk_size, len(grid))
        ao = numint.eval_ao(molecule, grid[start:stop])
        values[start:stop] = np.asarray(ao) @ selected_coefficients
    volumes = values.reshape(points_per_axis, points_per_axis, points_per_axis, 2)
    spacing = tuple(
        float((upper[axis] - lower[axis]) / (points_per_axis - 1)) for axis in range(3)
    )
    return lower, spacing, volumes


def infer_bonds(molecule) -> list[tuple[int, int]]:
    charges = np.asarray(molecule.atom_charges(), dtype=int)
    coordinates = np.asarray(molecule.atom_coords(), dtype=np.float64)
    bonds = []
    for first in range(len(charges)):
        for second in range(first + 1, len(charges)):
            distance_angstrom = (
                np.linalg.norm(coordinates[first] - coordinates[second])
                * BOHR_TO_ANGSTROM
            )
            threshold = 1.25 * (
                COVALENT_RADII_ANGSTROM.get(int(charges[first]), 0.8)
                + COVALENT_RADII_ANGSTROM.get(int(charges[second]), 0.8)
            )
            if 0.2 < distance_angstrom <= threshold:
                bonds.append((first, second))
    return bonds


def configure_pyvista():
    """Configure deterministic software-rendered VTK for headless servers."""
    cache_root = Path(tempfile.gettempdir()) / "orbital_pyvista_cache"
    matplotlib_cache = cache_root / "matplotlib"
    mesa_cache = cache_root / "mesa"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    mesa_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    os.environ.setdefault("MESA_SHADER_CACHE_DIR", str(mesa_cache))
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "PyVista/VTK is required for orbital rendering. Install pyvista "
            "and a Mesa off-screen runtime in the plotting environment."
        ) from exc
    pv.OFF_SCREEN = True
    return pv


def cylinder_between(pv, start: np.ndarray, end: np.ndarray, radius: float):
    direction = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length <= np.finfo(float).eps:
        raise ValueError("Cannot construct a zero-length bond cylinder")
    return pv.Cylinder(
        center=0.5 * (np.asarray(start) + np.asarray(end)),
        direction=direction,
        radius=radius,
        height=length,
        resolution=36,
        capping=True,
    )


def render_orbital_with_pyvista(
    result: DomainResult,
    volume: np.ndarray,
    lower: np.ndarray,
    spacing: tuple[float, float, float],
    isovalue: float,
    window_size: tuple[int, int],
) -> np.ndarray:
    """Render one MO with VTK contours and a lit two-color ball-and-stick model."""
    maximum = float(np.max(np.abs(volume)))
    if not np.isfinite(maximum) or maximum <= isovalue:
        raise ValueError(
            f"{result.dataset_id}: max |MO|={maximum:.4g} is not above "
            f"--iso-value={isovalue:.4g}; lower --iso-value."
        )

    pv = configure_pyvista()
    atom_coordinates = np.asarray(result.molecule.atom_coords(), dtype=np.float64)
    charges = np.asarray(result.molecule.atom_charges(), dtype=int)
    center, rotation = principal_frame(atom_coordinates)
    transformed_atoms = (atom_coordinates - center) @ rotation

    image_grid = pv.ImageData(
        dimensions=volume.shape,
        spacing=spacing,
        origin=tuple(float(value) for value in lower),
    )
    image_grid.point_data["mo"] = np.asarray(volume, dtype=np.float64).ravel(order="F")

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    try:
        plotter.enable_anti_aliasing("ssaa")
    except (AttributeError, ValueError):
        plotter.enable_anti_aliasing("msaa")
    try:
        plotter.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
    except (AttributeError, TypeError):
        pass

    for level, color in (
        (isovalue, POSITIVE_MO_COLOR),
        (-isovalue, NEGATIVE_MO_COLOR),
    ):
        if not float(np.min(volume)) < level < float(np.max(volume)):
            continue
        surface = image_grid.contour([level], scalars="mo")
        if surface.n_points == 0:
            continue
        surface.points = (np.asarray(surface.points) - center) @ rotation
        plotter.add_mesh(
            surface,
            color=color,
            opacity=0.50,
            smooth_shading=True,
            ambient=0.36,
            diffuse=0.62,
            specular=0.25,
            specular_power=24.0,
            show_edges=False,
        )

    bond_radius = 0.105 / BOHR_TO_ANGSTROM
    for first, second in infer_bonds(result.molecule):
        start = transformed_atoms[first]
        stop = transformed_atoms[second]
        midpoint = 0.5 * (start + stop)
        for segment_start, segment_stop, atomic_number in (
            (start, midpoint, int(charges[first])),
            (midpoint, stop, int(charges[second])),
        ):
            cylinder = cylinder_between(
                pv, segment_start, segment_stop, radius=bond_radius
            )
            plotter.add_mesh(
                cylinder,
                color=ATOM_COLORS.get(atomic_number, "#A0A0A0"),
                smooth_shading=True,
                ambient=0.30,
                diffuse=0.66,
                specular=0.30,
                specular_power=22.0,
            )

    for coordinate, atomic_number in zip(transformed_atoms, charges):
        radius_angstrom = BALL_RADII_ANGSTROM.get(int(atomic_number), 0.36)
        sphere = pv.Sphere(
            radius=radius_angstrom / BOHR_TO_ANGSTROM,
            center=coordinate,
            theta_resolution=48,
            phi_resolution=48,
        )
        plotter.add_mesh(
            sphere,
            color=ATOM_COLORS.get(int(atomic_number), "#A0A0A0"),
            smooth_shading=True,
            ambient=0.28,
            diffuse=0.66,
            specular=0.38,
            specular_power=30.0,
        )

    extent = max(float(np.max(np.ptp(transformed_atoms, axis=0))), 2.0)
    plotter.camera.position = (1.55 * extent, -2.65 * extent, 1.35 * extent)
    plotter.camera.focal_point = (0.0, 0.0, 0.0)
    plotter.camera.up = (0.0, 0.0, 1.0)
    plotter.camera.parallel_projection = True
    plotter.reset_camera()
    plotter.camera.zoom(1.12)
    screenshot = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()
    if screenshot.ndim != 3 or screenshot.shape[2] not in (3, 4):
        raise RuntimeError(f"Unexpected PyVista screenshot shape: {screenshot.shape}")
    return crop_rendered_image(screenshot)


def crop_rendered_image(
    image: np.ndarray, padding_fraction: float = 0.08
) -> np.ndarray:
    """Remove excess white VTK canvas while retaining a small optical margin."""
    rgb = np.asarray(image)[..., :3]
    foreground = np.any(rgb < 250, axis=2)
    rows, columns = np.nonzero(foreground)
    if rows.size == 0 or columns.size == 0:
        return image

    row_min, row_max = int(rows.min()), int(rows.max()) + 1
    column_min, column_max = int(columns.min()), int(columns.max()) + 1
    content_height = row_max - row_min
    content_width = column_max - column_min
    row_padding = max(6, int(round(padding_fraction * content_height)))
    column_padding = max(6, int(round(padding_fraction * content_width)))
    row_min = max(0, row_min - row_padding)
    row_max = min(image.shape[0], row_max + row_padding)
    column_min = max(0, column_min - column_padding)
    column_max = min(image.shape[1], column_max + column_padding)
    return image[row_min:row_max, column_min:column_max]


def draw_orbital_panel(
    header_ax,
    image_ax,
    rendered_image: np.ndarray,
    result: DomainResult,
    orbital_name: str,
    model_energy: float,
    reference_energy: float,
    panel_label: str,
):
    """Draw a bounded, aligned header above an orbital image.

    Keeping the text in its own axes prevents long energy labels from spilling
    into the neighbouring molecule or the spectrum y-axis.
    """
    header_ax.set_axis_off()
    header_ax.text(
        0.50,
        0.72,
        f"{result.dataset.upper()}  ·  {orbital_name}",
        transform=header_ax.transAxes,
        fontsize=7.0,
        fontweight="normal",
        ha="center",
        va="center",
        clip_on=True,
    )
    header_ax.text(
        0.01,
        0.72,
        panel_label,
        transform=header_ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="center",
        clip_on=False,
    )
    # Fixed label/value columns give all four panels identical text baselines
    # and align the decimal values independently of their sign.
    energy_text = (
        (0.08, "Model", "left"),
        (0.52, f"{model_energy * HARTREE_TO_EV:.2f} eV", "right"),
        (0.60, "DFT", "left"),
        (1.00, f"{reference_energy * HARTREE_TO_EV:.2f} eV", "right"),
    )
    for x_position, text, alignment in energy_text:
        header_ax.text(
            x_position,
            0.16,
            text,
            transform=header_ax.transAxes,
            fontsize=7.0,
            ha=alignment,
            va="center",
            clip_on=True,
        )

    image_ax.imshow(rendered_image, interpolation="lanczos")
    image_ax.set_axis_off()
    image_ax.set_anchor("C")


def energy_limits(
    model_energies: np.ndarray,
    reference_energies: np.ndarray,
    minimum: float | None,
    maximum: float | None,
) -> tuple[float, float]:
    all_energies = np.concatenate((model_energies, reference_energies))
    lower = float(np.min(all_energies)) if minimum is None else minimum
    upper = float(np.max(all_energies)) if maximum is None else maximum
    if lower >= upper:
        raise ValueError("Energy-window minimum must be below its maximum")
    padding = 0.025 * (upper - lower)
    return lower - padding, upper + padding


def draw_vertical_energy_spectrum(
    ax,
    result: DomainResult,
    energy_min: float | None,
    energy_max: float | None,
    panel_label: str,
    show_ylabel: bool,
    start_selector: str,
    end_selector: str,
):
    from matplotlib.patches import Rectangle

    start, end = resolve_spectrum_range(result, start_selector, end_selector)
    model_ev = result.model_energies[start : end + 1] * HARTREE_TO_EV
    reference_ev = result.reference_energies[start : end + 1] * HARTREE_TO_EV
    limits = energy_limits(model_ev, reference_ev, energy_min, energy_max)

    energy_span = limits[1] - limits[0]
    bar_height = max(0.0028 * energy_span, 0.012)
    frontier_indices = {result.nocc - 1: "HOMO", result.nocc: "LUMO"}
    spectrum_styles = (
        (model_ev, 0.06, 0.36, MODEL_COLOR, 0.94),
        (reference_ev, 0.58, 0.36, REFERENCE_COLOR, 0.88),
    )
    for energies, x_start, width, color, alpha in spectrum_styles:
        for orbital_index, energy in zip(range(start, end + 1), energies):
            if limits[0] <= energy <= limits[1]:
                is_frontier = orbital_index in frontier_indices
                current_height = (
                    max(4.0 * bar_height, 0.012 * energy_span)
                    if is_frontier
                    else bar_height
                )
                ax.add_patch(
                    Rectangle(
                        (x_start, float(energy) - 0.5 * current_height),
                        width,
                        current_height,
                        facecolor=color,
                        edgecolor="none",
                        alpha=1.0 if is_frontier else alpha,
                        rasterized=False,
                    )
                )
                if is_frontier:
                    ax.text(
                        x_start + 0.5 * width,
                        float(energy),
                        frontier_indices[orbital_index],
                        fontsize=5.2,
                        fontweight="bold",
                        color=color,
                        ha="center",
                        va="center",
                        clip_on=True,
                        zorder=3,
                        bbox={
                            "boxstyle": "round,pad=0.12",
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.90,
                        },
                    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(*limits)
    ax.set_xticks([])
    ax.set_xlabel("")
    ax.set_ylabel("Orbital energy (eV)" if show_ylabel else "", labelpad=1.5)
    ax.set_title(
        result.dataset.upper(),
        loc="center",
        pad=3,
    )
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.4, alpha=0.55, zorder=0)
    ax.text(
        -0.10,
        1.03,
        panel_label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def build_figure(results: Sequence[DomainResult], args):
    plt = configure_matplotlib()
    figure = plt.figure(
        figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4),
        constrained_layout=False,
    )
    figure.subplots_adjust(left=0.035, right=0.985, bottom=0.035, top=0.97)
    outer_grid = figure.add_gridspec(
        1,
        2,
        width_ratios=(1.38, 1.0),
        wspace=0.125,
    )
    orbital_grid = outer_grid[0, 0].subgridspec(2, 2, wspace=0.035, hspace=0.035)
    spectrum_grid = outer_grid[0, 1].subgridspec(
        2, 2, height_ratios=(0.90, 0.10), wspace=0.30, hspace=0.05
    )

    from matplotlib.patches import Patch

    legend_ax = figure.add_subplot(spectrum_grid[1, :])
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles=(
            Patch(facecolor=MODEL_COLOR, edgecolor="none", label="Model"),
            Patch(
                facecolor=REFERENCE_COLOR,
                edgecolor="none",
                label="DFT from density matrix",
            ),
        ),
        loc="center",
        ncol=2,
        handlelength=1.5,
        columnspacing=1.2,
    )

    orbital_axes = []
    for row in range(2):
        for column in range(2):
            cell_grid = orbital_grid[row, column].subgridspec(
                2, 1, height_ratios=(0.16, 0.84), hspace=0.0
            )
            orbital_axes.append(
                (
                    figure.add_subplot(cell_grid[0, 0]),
                    figure.add_subplot(cell_grid[1, 0]),
                )
            )
    for column, result in enumerate(results):
        lower, spacing, volumes = evaluate_frontier_orbitals(
            result,
            source=args.orbital_source,
            points_per_axis=args.cube_points,
            padding_angstrom=args.cube_padding,
            ao_chunk_size=args.ao_chunk_size,
        )
        for row, (name, orbital_index) in enumerate(
            (("HOMO", result.nocc - 1), ("LUMO", result.nocc))
        ):
            header_ax, image_ax = orbital_axes[row * 2 + column]
            rendered_image = render_orbital_with_pyvista(
                result,
                volumes[..., row],
                lower,
                spacing,
                args.iso_value,
                (args.render_width, args.render_height),
            )
            draw_orbital_panel(
                header_ax,
                image_ax,
                rendered_image,
                result,
                name,
                float(result.model_energies[orbital_index]),
                float(result.reference_energies[orbital_index]),
                chr(ord("a") + row * 2 + column),
            )

    for column, result in enumerate(results):
        ax = figure.add_subplot(spectrum_grid[0, column])
        draw_vertical_energy_spectrum(
            ax,
            result,
            args.energy_min,
            args.energy_max,
            chr(ord("e") + column),
            show_ylabel=column == 0,
            start_selector=args.spectrum_start,
            end_selector=args.spectrum_end,
        )

    return figure


def save_source_data(results: Sequence[DomainResult], output_dir: Path):
    energy_path = output_dir / "orbital_energies.csv"
    with energy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "dataset",
                "dataset_id",
                "model",
                "source",
                "orbital_index",
                "occupation",
                "frontier_label",
                "energy_hartree",
                "energy_ev",
            ),
        )
        writer.writeheader()
        for result in results:
            for source, energies in (
                ("model", result.model_energies),
                ("dft_density_matrix", result.reference_energies),
            ):
                for index, energy in enumerate(energies):
                    frontier = ""
                    if index == result.nocc - 1:
                        frontier = "HOMO"
                    elif index == result.nocc:
                        frontier = "LUMO"
                    writer.writerow(
                        {
                            "dataset": result.dataset,
                            "dataset_id": result.dataset_id,
                            "model": result.model_name,
                            "source": source,
                            "orbital_index": index + 1,
                            "occupation": 2 if index < result.nocc else 0,
                            "frontier_label": frontier,
                            "energy_hartree": f"{float(energy):.12g}",
                            "energy_ev": f"{float(energy * HARTREE_TO_EV):.12g}",
                        }
                    )

            np.savez_compressed(
                output_dir / f"{result.dataset}_largest_test_orbitals.npz",
                dataset_id=result.dataset_id,
                model_derivative="automatic_differentiation",
                symbols=np.asarray(result.record["symbols"]),
                coordinates=np.asarray(result.record["coords"], dtype=np.float64),
                coordinate_unit=result.record["unit"],
                model_density_matrix=result.model_dm,
                dft_density_matrix=result.reference_dm,
                model_orbital_energies_hartree=result.model_energies,
                model_mo_coefficients=result.model_coefficients,
                dft_orbital_energies_hartree=result.reference_energies,
                dft_mo_coefficients=result.reference_coefficients,
                nocc=result.nocc,
            )
    return energy_path


def export_figure(figure, output_dir: Path, formats: Sequence[str]):
    import matplotlib.pyplot as plt

    stem = output_dir / "figure_largest_test_orbitals_dos"
    for output_format in formats:
        path = stem.with_suffix(f".{output_format}")
        save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if output_format in {"png", "tiff"}:
            save_kwargs["dpi"] = PUBLICATION_DPI
        figure.savefig(path, **save_kwargs)
        print(f"Saved {path}")
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot HOMO/LUMO isosurfaces and a configurable model-vs-DFT orbital "
            "window for the largest QM9 and VQM24 test molecules."
        )
    )
    parser.add_argument(
        "--qm9-archive", type=Path, default=DEFAULT_QM9_ARCHIVE
    )
    parser.add_argument(
        "--vqm24-npz", type=Path, default=DEFAULT_VQM24_NPZ
    )
    parser.add_argument("--qm9-data-split", type=Path, default=None)
    parser.add_argument("--vqm24-data-split", type=Path, default=None)
    parser.add_argument(
        "--qm9-checkpoint",
        default=None,
        help="New QM9 checkpoint; defaults to painn_qm9_l1/best_model.pth.",
    )
    parser.add_argument(
        "--vqm24-checkpoint",
        default=None,
        help="New VQM24 checkpoint; defaults to painn_vqm24_l1/best_model.pth.",
    )
    parser.add_argument(
        "--largest-by",
        choices=("atoms", "aos"),
        default="atoms",
        help="Definition of largest; atom count is primary by default.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--reference-backend",
        choices=("cpu", "gpu"),
        default="gpu",
        help="Backend for the new density-fitted reference SCF calculations.",
    )
    parser.add_argument(
        "--painn-grid-chunk-size",
        type=int,
        default=0,
        help="0 uses adaptive CUDA chunking.",
    )
    parser.add_argument(
        "--orbital-source",
        choices=("model", "dft"),
        default="model",
        help="Eigensystem used for the four HOMO/LUMO isosurfaces.",
    )
    parser.add_argument("--cube-points", type=int, default=56)
    parser.add_argument("--cube-padding", type=float, default=3.0, help="Angstrom")
    parser.add_argument("--ao-chunk-size", type=int, default=32768)
    parser.add_argument(
        "--iso-value",
        type=float,
        default=0.04,
        help="MO isosurface magnitude; larger values produce tighter lobes.",
    )
    parser.add_argument(
        "--render-width",
        type=int,
        default=1100,
        help="PyVista off-screen width for each orbital panel in pixels.",
    )
    parser.add_argument(
        "--render-height",
        type=int,
        default=850,
        help="PyVista off-screen height for each orbital panel in pixels.",
    )
    parser.add_argument(
        "--energy-min",
        type=float,
        default=None,
        help="Optional spectrum y-axis minimum in eV; CSV retains all orbitals.",
    )
    parser.add_argument(
        "--energy-max",
        type=float,
        default=None,
        help="Optional spectrum y-axis maximum in eV; CSV retains all orbitals.",
    )
    parser.add_argument(
        "--spectrum-start",
        type=parse_orbital_selector,
        default="HOMO-10",
        help="First plotted orbital, e.g. HOMO-10, HOMO-3, or one-based index.",
    )
    parser.add_argument(
        "--spectrum-end",
        type=parse_orbital_selector,
        default="LUMO+10",
        help="Last plotted orbital, e.g. LUMO+10, LUMO+5, or one-based index.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg", "tiff"),
        default=("png", "pdf", "svg"),
    )
    parser.add_argument(
        "--out", type=Path, default=SCRIPT_DIR / "results"
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args):
    if args.cube_points < 24:
        parser.error("--cube-points must be at least 24")
    if args.cube_padding <= 0:
        parser.error("--cube-padding must be positive")
    if args.ao_chunk_size <= 0:
        parser.error("--ao-chunk-size must be positive")
    if args.iso_value <= 0:
        parser.error("--iso-value must be positive")
    if args.render_width < 400 or args.render_height < 400:
        parser.error("--render-width and --render-height must be at least 400")
    if args.painn_grid_chunk_size < 0:
        parser.error("--painn-grid-chunk-size must be non-negative")
    if (
        args.energy_min is not None
        and args.energy_max is not None
        and args.energy_min >= args.energy_max
    ):
        parser.error("--energy-min must be smaller than --energy-max")


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    args.qm9_archive = args.qm9_archive.expanduser().resolve()
    args.vqm24_npz = args.vqm24_npz.expanduser().resolve()
    for path in (args.qm9_archive, args.vqm24_npz):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    results = [evaluate_domain(dataset, args) for dataset in ("qm9", "vqm24")]

    energy_path = save_source_data(results, args.out)
    figure = build_figure(results, args)
    export_figure(figure, args.out, args.formats)

    manifest = {
        "result_schema_version": 3,
        "figure": "largest_test_orbitals_dos",
        "qm9_archive": str(args.qm9_archive),
        "vqm24_npz": str(args.vqm24_npz),
        "reference_method": "density-fitted PBE/def2-SVP SCF, grid level 3",
        "reference_backend": args.reference_backend,
        "model_derivative": "automatic differentiation",
        "largest_by": args.largest_by,
        "orbital_surface_source": args.orbital_source,
        "orbital_renderer": "PyVista/VTK off-screen ball-and-stick",
        "iso_value": args.iso_value,
        "cube_points_per_axis": args.cube_points,
        "render_size_pixels": [args.render_width, args.render_height],
        "energy_window_ev": [args.energy_min, args.energy_max],
        "requested_spectrum_range": [args.spectrum_start, args.spectrum_end],
        "domain_result_source": "computed_current_run",
        "source_data": str(energy_path),
        "domains": [
            {
                "dataset": result.dataset,
                "dataset_id": result.dataset_id,
                "model": result.model_name,
                "checkpoint": result.checkpoint,
                "natm": len(result.record["symbols"]),
                "nao": result.record["nao"],
                "nelec": result.record["nelec"],
                "basis": result.record["basis"],
                "xc": result.record["xc"],
                "n_orbitals": len(result.model_energies),
                "plotted_orbital_indices_1based": [
                    index + 1
                    for index in resolve_spectrum_range(
                        result, args.spectrum_start, args.spectrum_end
                    )
                ],
            }
            for result in results
        ],
    }
    manifest_path = args.out / "analysis_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {energy_path}")
    print(f"Saved {manifest_path}")


if __name__ == "__main__":
    main()
