#!/usr/bin/env python3
"""Draw the large-system benchmark molecule with RDKit and ASE.

RDKit reads the XYZ coordinates and infers connectivity and bond orders for a
neutral molecule. ASE renders the 3D atomic positions from a chosen viewpoint.
One stick is drawn for each RDKit bond to keep the 620-atom cage legible.

Run from the repository root::

    python DeepHartree/scripts/plot_and_analysis/Large_sys/plot_cage_3d.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.visualize.plot import Matplotlib as ASEMatplotlib
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


FIGURE_WIDTH_MM = 183.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
FIGURE_HEIGHT_IN = 6.80
PUBLICATION_DPI = 600
# The manuscript places this PDF at half the text width; these sizes render at
# about 9 pt (title) and 7 pt (legend) after LaTeX scales the figure down.
TITLE_FONT_SIZE = 18.0
LEGEND_FONT_SIZE = 14.0

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_XYZ = SCRIPT_DIR.parents[1] / "Large_sys_wallclocktime" / "structures" / "cage_bo3.xyz"
DEFAULT_OUTPUT = SCRIPT_DIR / "cage_bo3_3d.pdf"

# Muted element colors follow the palette in plot_qm9_ad_properties.py.
# Radii are drawing sizes in angstroms, not bond-detection cutoffs.
ELEMENT_STYLE = {
    "H": ("#F7F7F7", 0.15),
    "C": ("#626A70", 0.29),
    "N": ("#5F7F9F", 0.34),
    "O": ("#AA7279", 0.34),
    "F": ("#6E9074", 0.32),
    "P": ("#B49A57", 0.38),
    "S": ("#B49A57", 0.38),
    "Cl": ("#6E9074", 0.38),
}


def apply_figure_style() -> None:
    """Match the typography and export settings of plot_qm9_ad_properties.py."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": TITLE_FONT_SIZE,
            "axes.titleweight": "normal",
            "axes.titlelocation": "center",
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#666666",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.fontsize": LEGEND_FONT_SIZE,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": PUBLICATION_DPI,
            "axes.unicode_minus": True,
        }
    )


def read_molecule(path: Path, charge: int) -> Chem.Mol:
    """Use RDKit to determine connectivity and bond orders from an XYZ file."""
    if not path.is_file():
        raise FileNotFoundError(path)
    molecule = Chem.MolFromXYZFile(str(path))
    if molecule is None or molecule.GetNumConformers() != 1:
        raise ValueError(f"RDKit could not read a single XYZ structure from {path}")
    try:
        rdDetermineBonds.DetermineBonds(molecule, charge=charge)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"RDKit could not assign bonds for {path}: {exc}") from exc
    missing = {atom.GetSymbol() for atom in molecule.GetAtoms()} - ELEMENT_STYLE.keys()
    if missing:
        raise ValueError(f"No drawing style defined for elements: {sorted(missing)}")
    return molecule


def draw_molecule(
    molecule: Chem.Mol,
    output: Path,
    rotation: str,
    show_hydrogens: bool,
) -> None:
    apply_figure_style()
    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    coordinates = molecule.GetConformer().GetPositions()
    visible_indices = [
        index for index, symbol in enumerate(symbols)
        if show_hydrogens or symbol != "H"
    ]
    if not visible_indices:
        raise ValueError("No atoms remain after hiding hydrogens")
    index_map = {original: shown for shown, original in enumerate(visible_indices)}
    shown_symbols = [symbols[index] for index in visible_indices]
    atoms = Atoms(symbols=shown_symbols, positions=coordinates[visible_indices])
    colors = [ELEMENT_STYLE[symbol][0] for symbol in shown_symbols]
    radii = [ELEMENT_STYLE[symbol][1] for symbol in shown_symbols]

    figure = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN))
    axis = figure.add_axes((0.04, 0.09, 0.92, 0.84))
    renderer = ASEMatplotlib(
        atoms, axis, rotation=rotation, radii=radii, colors=colors,
        show_unit_cell=0, auto_bbox_size=1.04,
    )
    renderer.write()

    # Project RDKit's bonds with ASE's camera so atoms and sticks align.
    # Bonds sit behind the atom patches for readability.
    projected = renderer.positions[:, :2]
    depth = renderer.positions[:, 2]
    depth_fraction = (depth - depth.min()) / max(float(np.ptp(depth)), 1.0)
    bond_color = np.asarray(to_rgb("#888888"))
    bond_segments = []
    bond_colors = []
    for bond in molecule.GetBonds():
        first = index_map.get(bond.GetBeginAtomIdx())
        second = index_map.get(bond.GetEndAtomIdx())
        if first is None or second is None:
            continue
        bond_segments.append(projected[[first, second]])
        shade = 0.60 + 0.35 * (depth_fraction[first] + depth_fraction[second]) / 2
        bond_colors.append(1 - shade * (1 - bond_color))
    axis.add_collection(LineCollection(bond_segments, colors=bond_colors,
                                       linewidths=0.55, zorder=0.5))
    for patch, atom_index in zip(axis.patches, np.argsort(depth)):
        atom_color = np.asarray(to_rgb(colors[atom_index]))
        shade = 0.70 + 0.30 * depth_fraction[atom_index]
        patch.set_facecolor(1 - shade * (1 - atom_color))
        patch.set_edgecolor("#666666")
        patch.set_linewidth(0.22)
    axis.set_axis_off()
    axis.set_title(f"{molecule.GetNumAtoms()}-atom organic cage", pad=7.0)

    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=8.0,
               markerfacecolor=ELEMENT_STYLE[symbol][0], markeredgecolor="#666666",
               markeredgewidth=0.65, label=symbol)
        for symbol in dict.fromkeys(shown_symbols)
    ]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles),
                  bbox_to_anchor=(0.5, 0.025), handletextpad=0.45, columnspacing=1.5)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=PUBLICATION_DPI, bbox_inches="tight", pad_inches=0.025)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ, help="Input XYZ structure")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG, PDF, or SVG")
    parser.add_argument("--charge", type=int, default=0, help="Molecular charge for RDKit bond assignment")
    parser.add_argument("--rotation", default="23x,-62z", help="ASE camera rotation, e.g. 23x,-62z")
    parser.add_argument("--hide-hydrogens", action="store_true", help="Show only the heavy-atom skeleton")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".png", ".pdf", ".svg"}:
        parser.error("--output must end in .png, .pdf, or .svg")
    molecule = read_molecule(args.xyz, args.charge)
    draw_molecule(molecule, args.output, args.rotation, not args.hide_hydrogens)
    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    print(f"Saved {args.output} ({molecule.GetNumAtoms()} atoms, "
          f"{molecule.GetNumBonds()} RDKit bonds; elements: {dict(Counter(symbols))})")


if __name__ == "__main__":
    main()
