#!/usr/bin/env python
"""
Evaluate electronic-structure properties on the test set using a trained
PaiNN model.  No SCF iteration — the model predicts the electron
density, the effective Hamiltonian is diagonalized once, and energies,
orbitals, and PaiNN multipoles are computed from the resulting density
matrix. The stored test-set density matrix is used only to evaluate occupied-subspace
overlap with the model density matrix.

Usage
-----
python scripts/evaluate_test_electronic_structure.py \
    --model painn --dataset qm9 \
    --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
    --max-mols 5
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dataset_records import PROJECT_DIRS, iter_test_molecules, read_run_config
from model_density_matrix import (
    load_model_and_params,
    predict_density_and_dm,
)
from postprocess_electronic_structure import (
    build_molecule,
    compute_electronic_structure,
    occupied_subspace_overlap,
)


# ---------------------------------------------------------------------------
# Data-split parsing
# ---------------------------------------------------------------------------

def load_test_ids(data_split_path):
    """Return the list of ``shard::mol_id`` test-set identifiers."""
    with open(data_split_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["test_ids"]


def prepare_resume_output(output_path):
    """Return completed dataset IDs and repair an interrupted JSONL tail."""
    output_path = Path(output_path)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return set()

    records_by_id = {}
    record_order = []
    needs_rewrite = False
    invalid_lines = 0

    with open(output_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                needs_rewrite = True
                continue

            dataset_id = record.get("dataset_id") if isinstance(record, dict) else None
            if not isinstance(dataset_id, str) or not dataset_id:
                invalid_lines += 1
                needs_rewrite = True
                continue
            if dataset_id in records_by_id:
                needs_rewrite = True
            else:
                record_order.append(dataset_id)
            records_by_id[dataset_id] = record

    if needs_rewrite:
        temporary_path = output_path.with_name(output_path.name + ".resume.tmp")
        with open(temporary_path, "w", encoding="utf-8") as handle:
            for dataset_id in record_order:
                handle.write(
                    json.dumps(records_by_id[dataset_id], allow_nan=False) + "\n"
                )
        temporary_path.replace(output_path)
        print(
            f"Resume: repaired {output_path}; removed {invalid_lines} invalid "
            "or incomplete lines and duplicate records."
        )

    return set(records_by_id)


# ---------------------------------------------------------------------------
# Density consistency
# ---------------------------------------------------------------------------

def compute_density_observables(
    mol, grid_coords, grid_weights, rho_in, dm_model
):
    """Integrate the predicted density and compare it with DM reconstruction.

    .. math::

        \\Delta\\rho = \\frac{1}{N_e} \\sum_g w_g |\\rho_{in}(r_g) - \\rho_{out}(r_g)|

    where *\\rho_out* is reconstructed from *dm_model* on the same grid.
    """
    from pyscf import dft

    nelec = float(mol.nelectron)
    grid_coords = np.asarray(grid_coords, dtype=np.float64)
    grid_weights = np.asarray(grid_weights, dtype=np.float64)
    rho_in = np.asarray(rho_in, dtype=np.float64)
    nelec_from_rho_in = float(np.dot(grid_weights, rho_in))
    chunk_size = 8192
    total_l1 = 0.0

    for start in range(0, len(grid_coords), chunk_size):
        end = min(start + chunk_size, len(grid_coords))
        coords_chunk = grid_coords[start:end]
        weights_chunk = grid_weights[start:end]
        rho_in_chunk = rho_in[start:end]

        ao = dft.numint.eval_ao(mol, coords_chunk)
        rho_out_chunk = dft.numint.eval_rho(mol, ao, dm_model)

        total_l1 += np.sum(
            weights_chunk * np.abs(rho_in_chunk - rho_out_chunk)
        )

    return {
        "density_l1_per_electron": float(total_l1 / nelec),
        "nelec_from_rho": nelec_from_rho_in,
        "electron_error": nelec_from_rho_in - nelec,
    }


def compute_gaussian_multipoles(mol, electron_charges, electron_centers):
    """Compute multipoles analytically from all model Gaussian centers.

    Gaussian widths do not enter: their intrinsic second moments are
    isotropic and cancel in the traceless quadrupole.
    """
    nuclear_coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    nuclear_charges = np.asarray(mol.atom_charges(), dtype=np.float64)
    electron_charges = np.asarray(electron_charges, dtype=np.float64)
    electron_centers = np.asarray(electron_centers, dtype=np.float64)

    dipole = (
        np.einsum("i,ix->x", nuclear_charges, nuclear_coords)
        - np.einsum("i,ix->x", electron_charges, electron_centers)
    )
    second_moment = (
        np.einsum("i,ia,ib->ab", nuclear_charges, nuclear_coords, nuclear_coords)
        - np.einsum(
            "i,ia,ib->ab", electron_charges, electron_centers, electron_centers
        )
    )
    quadrupole_tensor = (
        1.5 * second_moment
        - 0.5 * np.trace(second_moment) * np.eye(3, dtype=np.float64)
    )
    quadrupole = [
        quadrupole_tensor[0, 0],
        quadrupole_tensor[1, 1],
        quadrupole_tensor[2, 2],
        quadrupole_tensor[0, 1],
        quadrupole_tensor[0, 2],
        quadrupole_tensor[1, 2],
    ]
    return [float(x) for x in dipole], [float(x) for x in quadrupole]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate test-set electronic structure from a trained model"
    )
    ap.add_argument(
        "--model", required=True, choices=("painn",),
    )
    ap.add_argument(
        "--dataset", required=True, choices=("qm9", "vqm24"),
    )
    ap.add_argument(
        "--dataset-dir", required=True,
    )
    ap.add_argument(
        "--data-split", default=None,
    )
    ap.add_argument(
        "--checkpoint", default=None,
    )
    ap.add_argument(
        "--output", default=None,
    )
    ap.add_argument(
        "--max-mols", type=int, default=None,
    )
    ap.add_argument(
        "--grids-level", type=int, default=None,
        help="Override dataset grid level.  Default: use the dataset config value.",
    )
    ap.add_argument(
        "--lebedev-order", type=int, default=11,
    )
    ap.add_argument(
        "--xc", default=None,
        help="Override XC functional.  Default: use the dataset config value.",
    )
    ap.add_argument(
        "--device", default="cuda",
    )
    ap.add_argument(
        "--painn-derivative",
        choices=("autograd", "hybrid7"),
        default="autograd",
        help=(
            "PaiNN spatial derivative method. autograd is exact and remains "
            "the default; hybrid7 enables the accelerated approximation."
        ),
    )
    ap.add_argument(
        "--painn-fd-step",
        type=float,
        default=0.04,
        help="Finite-difference spacing in Bohr for PaiNN hybrid7.",
    )
    ap.add_argument(
        "--painn-grid-chunk-size",
        type=int,
        default=0,
        help=(
            "Maximum original grid points per PaiNN derivative batch. "
            "0 (default) selects the size adaptively from CUDA memory."
        ),
    )
    args = ap.parse_args()
    if args.painn_fd_step <= 0.0:
        ap.error("--painn-fd-step must be positive")
    if args.painn_grid_chunk_size < 0:
        ap.error("--painn-grid-chunk-size must be non-negative")

    project_dir = PROJECT_DIRS[(args.model, args.dataset)]

    data_split_path = args.data_split
    if data_split_path is None:
        data_split_path = project_dir / "training_results" / "data_split.json"
    data_split_path = Path(data_split_path)

    output_path = args.output
    if output_path is None:
        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)
        method_suffix = (
            f"_{args.painn_derivative}"
            if args.painn_derivative != "autograd"
            else ""
        )
        output_path = (
            output_dir
            / f"{args.model}_{args.dataset}{method_suffix}_test_esprops.jsonl"
        )
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- load test IDs ----
    test_ids = load_test_ids(str(data_split_path))
    if args.max_mols is not None:
        test_ids = test_ids[: args.max_mols]
    print(f"Test set: {len(test_ids)} molecules from {data_split_path}")

    completed_ids = prepare_resume_output(output_path)
    pending_test_ids = [
        dataset_id for dataset_id in test_ids if dataset_id not in completed_ids
    ]
    n_skipped = len(test_ids) - len(pending_test_ids)
    if n_skipped:
        print(
            f"Resume: found {n_skipped} completed molecules in {output_path}; "
            f"{len(pending_test_ids)} remain."
        )
    if not pending_test_ids:
        print(f"Done: all {len(test_ids)} requested molecules are already complete.")
        return

    # ---- read dataset run_config ----
    config = read_run_config(args.dataset_dir)

    # ---- load model once ----
    print(f"Loading {args.model}/{args.dataset} model...")
    print(
            "PaiNN derivative: "
            f"{args.painn_derivative}; chunk limit="
            f"{args.painn_grid_chunk_size or 'adaptive'}"
            + (
                f"; h={args.painn_fd_step:g} Bohr"
                if args.painn_derivative == "hybrid7"
                else ""
            )
        )
    model, param, _project_dir, checkpoint_path = load_model_and_params(
        args.model,
        args.dataset,
        checkpoint_path=args.checkpoint,
        device=args.device,
        lebedev_order=args.lebedev_order,
    )

    # ---- process molecules in test_ids order ----
    print(f"Writing results to {output_path}")
    n_processed = 0

    with open(output_path, "a", encoding="utf-8") as out_f:
        for tid, rec, reference_dm in iter_test_molecules(
            args.dataset_dir,
            pending_test_ids,
            config,
            grids_level=args.grids_level,
            xc=args.xc,
        ):
            n_processed += 1
            print(
                f"[{n_skipped + n_processed}/{len(test_ids)}] {tid}"
            )

            mol = build_molecule(rec)

            (
                rho_in,
                gaussian_charges,
                gaussian_centers,
                grid_coords,
                grid_weights,
                dm_model,
                orbital_energies,
            ) = predict_density_and_dm(
                args.model,
                model,
                mol,
                param,
                device=args.device,
                grid_level=rec["grids_level"],
                chunk_size=args.painn_grid_chunk_size,
                xc=rec["xc"],
                painn_derivative=args.painn_derivative,
                painn_fd_step=args.painn_fd_step,
                painn_report_chunks=False,
            )

            esprops = compute_electronic_structure(
                rec,
                dm_model,
                mol=mol,
                check_electron_count=False,
                compute_orbitals=False,
                compute_multipoles=True,
            )

            dipole, quadrupole = esprops["dipole"], esprops["quadrupole"]

            homo, lumo, homo_lumo_gap = orbital_energies

            density_observables = compute_density_observables(
                mol, grid_coords, grid_weights, rho_in, dm_model
            )
            occupied_overlap = occupied_subspace_overlap(
                mol, dm_model, reference_dm
            )

            result = {
                "model": args.model,
                "dataset": args.dataset,
                "dataset_id": tid,
                "shard": rec["shard"],
                "mol_id": rec["mol_id"],
                "checkpoint": checkpoint_path,
                "painn_derivative": (
                    args.painn_derivative
                ),
                "painn_fd_step_bohr": (
                    args.painn_fd_step
                    if args.model == "painn"
                    and args.painn_derivative == "hybrid7"
                    else None
                ),
                "painn_grid_chunk_size": (
                    args.painn_grid_chunk_size
                    if args.model == "painn"
                    else None
                ),
                "energy": esprops["energy"],
                "E_kin": esprops["E_kin"],
                "E_ne": esprops["E_ne"],
                "E_J": esprops["E_J"],
                "E_xc": esprops["E_xc"],
                "homo": homo,
                "lumo": lumo,
                "homo_lumo_gap": homo_lumo_gap,
                "dipole": dipole,
                "quadrupole": quadrupole,
                "occupied_subspace_overlap": occupied_overlap,
                "density_l1_per_electron": density_observables[
                    "density_l1_per_electron"
                ],
                "nelec_from_rho": density_observables["nelec_from_rho"],
                "electron_error": density_observables["electron_error"],
                "dm_symmetry_error": esprops["dm_symmetry_error"],
                "charge": rec["charge"],
                "spin": rec["spin"],
                "natm": len(rec["symbols"]),
                "nao": rec["nao"],
                "basis": rec["basis"],
                "xc": rec["xc"],
                "grids_level": rec["grids_level"],
            }

            out_f.write(json.dumps(result, allow_nan=False) + "\n")
            out_f.flush()

    print(
        f"Done: {n_processed} newly processed, "
        f"{n_skipped + n_processed}/{len(test_ids)} total → {output_path}"
    )


if __name__ == "__main__":
    main()
