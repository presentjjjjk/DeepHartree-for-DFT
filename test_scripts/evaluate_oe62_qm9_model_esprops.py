#!/usr/bin/env python3
"""Predict OE62 energy components with a model trained on QM9.

The input manifest must contain only H/C/N/O/F molecules.  For every selected
OE62 geometry, the QM9 PaiNN model predicts a density,
which is converted into an AO density matrix through one Hamiltonian build and
diagonalization, without SCF iteration.  Energies are saved as JSONL and the
script can resume an interrupted run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compute_oe62_reference_esprops import completed_ids, iter_selected_molecules
from select_oe62_hcnof_sample import load_selection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate OE62 energy components using a QM9-trained density model"
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--model", choices=("painn",), default="painn")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="results/oe62_hcnof_1000_qm9_painn_esprops.jsonl")
    parser.add_argument("--errors", default=None)
    parser.add_argument("--max-mols", type=int, default=None)
    parser.add_argument("--grids-level", type=int, default=None)
    parser.add_argument("--lebedev-order", type=int, default=11)
    parser.add_argument("--xc", default=None)
    parser.add_argument(
        "--painn-derivative", choices=("autograd", "hybrid7"), default="hybrid7"
    )
    parser.add_argument("--painn-fd-step", type=float, default=0.04)
    parser.add_argument("--painn-grid-chunk-size", type=int, default=0)
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()
    if args.painn_fd_step <= 0.0:
        parser.error("--painn-fd-step must be positive")
    if args.painn_grid_chunk_size < 0:
        parser.error("--painn-grid-chunk-size must be non-negative")

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    selection_path = Path(args.selection).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = Path(args.errors).expanduser() if args.errors else output_path.with_suffix(".errors.jsonl")
    manifest = load_selection(selection_path)
    requested = manifest["selected"]
    if args.max_mols is not None:
        requested = requested[: args.max_mols]
    requested_ids = {item["dataset_id"] for item in requested}
    done = completed_ids(output_path) & requested_ids
    print(f"Selection: {len(requested)} molecules from {selection_path}")
    print(f"Resume: {len(done)} completed; {len(requested) - len(done)} pending")
    print(f"Loading QM9-trained {args.model} model on {args.device}")
    # Keep ``--help`` available on data-preparation nodes that do not have the
    # PyTorch/GPU inference environment installed.
    from model_density_matrix import load_model_and_params, predict_density_and_dm
    from postprocess_electronic_structure import build_molecule, compute_electronic_structure

    model, param, _project_dir, checkpoint_path = load_model_and_params(
        args.model,
        "qm9",
        checkpoint_path=args.checkpoint,
        device=args.device,
        lebedev_order=args.lebedev_order,
    )

    processed = errors = 0
    with output_path.open("a", encoding="utf-8") as output, error_path.open("a", encoding="utf-8") as error_output:
        for rec, _unused_dm in iter_selected_molecules(dataset_dir, selection_path, with_dm=False):
            if rec["dataset_id"] not in requested_ids or rec["dataset_id"] in done:
                continue
            processed += 1
            try:
                if args.grids_level is not None:
                    rec["grids_level"] = args.grids_level
                if args.xc is not None:
                    rec["xc"] = args.xc
                mol = build_molecule(rec)
                (
                    _rho,
                    _gaussian_charges,
                    _gaussian_centers,
                    _grid_coords,
                    _grid_weights,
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
                props = compute_electronic_structure(
                    rec,
                    dm_model,
                    mol=mol,
                    check_electron_count=False,
                    compute_orbitals=False,
                    compute_multipoles=False,
                )
                homo, lumo, homo_lumo_gap = orbital_energies
                result = {
                    "status": "ok",
                    "method": "qm9_trained_model_one_shot_density_matrix",
                    "model": args.model,
                    "checkpoint": checkpoint_path,
                    "dataset_id": rec["dataset_id"],
                    "shard": rec["shard"],
                    "mol_id": rec["mol_id"],
                    "energy": props["energy"],
                    "E_kin": props["E_kin"],
                    "E_ne": props["E_ne"],
                    "E_J": props["E_J"],
                    "E_xc": props["E_xc"],
                    "homo": homo,
                    "lumo": lumo,
                    "homo_lumo_gap": homo_lumo_gap,
                    "dm_symmetry_error": props["dm_symmetry_error"],
                    "natm": len(rec["symbols"]),
                    "symbols": rec["symbols"],
                    "basis": rec["basis"],
                    "xc": rec["xc"],
                    "grids_level": rec["grids_level"],
                    "painn_derivative": args.painn_derivative,
                    "painn_fd_step_bohr": args.painn_fd_step,
                }
                output.write(json.dumps(result, allow_nan=False) + "\n")
                output.flush()
                print(f"[{processed}] {rec['dataset_id']}")
            except Exception as exc:
                errors += 1
                result = {
                    "status": "error",
                    "dataset_id": rec["dataset_id"],
                    "shard": rec["shard"],
                    "mol_id": rec["mol_id"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                error_output.write(json.dumps(result, ensure_ascii=False) + "\n")
                error_output.flush()
                print(f"[ERROR] {rec['dataset_id']}: {type(exc).__name__}")
                if args.stop_on_error:
                    raise
    print(f"Done: {processed - errors} successful, {errors} failed → {output_path}")


if __name__ == "__main__":
    main()
