#!/usr/bin/env python
"""Measure GPU4PySCF SCF cycles with a learned density-matrix guess.

For every molecule in the *saved* QM9 or VQM24 test split, this script
constructs a density matrix from the selected PaiNN model, supplies it
as ``dm0`` to a density-fitted GPU4PySCF RKS calculation, and records the SCF
iteration count. ``summary.jsonl`` provides the corresponding MINAO cycle
count, while ``run_config.json`` supplies the exact reference SCF settings.
Results are written after every molecule, so a long run can be resumed safely.

Examples
--------
The model density matrix is only a starting point: the reported energy and
convergence status are from a fresh GPU4PySCF SCF procedure with density
fitting enabled.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "test_scripts" / "results"
CSV_FIELDS = (
    "dataset_id",
    "model",
    "dataset",
    "checkpoint",
    "basis",
    "xc",
    "guess_grid_level",
    "scf_grid_level",
    "auxbasis",
    "reference_niter",
    "reference_used_newton",
    "ric",
    "comparison",
    "scf_converged",
    "scf_iterations",
    "scf_energy_hartree",
    "guess_seconds",
    "scf_seconds",
    "total_seconds",
    "status",
    "error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate density-fitted GPU4PySCF SCF iterations on a saved "
            "QM9/VQM24 test split using model density matrices as dm0."
        )
    )
    parser.add_argument("--model", required=True, choices=("painn",))
    parser.add_argument("--dataset", required=True, choices=("qm9", "vqm24"))
    parser.add_argument(
        "--dataset-dir", required=True, type=Path,
        help="Directory containing the HDF5 shards used for training.",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Weight file relative to the selected model project (default: auto-discover).",
    )
    parser.add_argument(
        "--data-split", type=Path, default=None,
        help="Saved data_split.json (default: selected project's training_results file).",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output CSV (default: scripts/results/<model>_<dataset>_test_scf_iterations.csv).",
    )
    parser.add_argument(
        "--summary-output", type=Path, default=None,
        help="Summary JSON path (default: beside --output).",
    )
    parser.add_argument(
        "--reference-summary", type=Path, default=None,
        help="Dataset summary.jsonl with MINAO niter values (default: <dataset-dir>/summary.jsonl).",
    )
    parser.add_argument(
        "--reference-config", type=Path, default=None,
        help="Dataset run_config.json for reference SCF settings (default: <dataset-dir>/run_config.json).",
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="CUDA device for both model inference and GPU4PySCF (default: cuda:0).",
    )
    parser.add_argument(
        "--xc", default=None,
        help="Must match run_config.json xc; omitted uses its value.",
    )
    parser.add_argument(
        "--guess-grid-level", type=int, default=3,
        help="Grid level for model dm0 construction only (default: 3).",
    )
    parser.add_argument(
        "--scf-grid-level", type=int, default=None,
        help="Must match run_config.json grids_level; omitted uses its value.",
    )
    parser.add_argument(
        "--auxbasis", default=None,
        help="Must match run_config.json auxbasis; omitted uses its value.",
    )
    parser.add_argument("--conv-tol", type=float, default=None,
                        help="Must match run_config.json conv_tol; omitted uses its value.")
    parser.add_argument("--max-cycle", type=int, default=None,
                        help="Must match run_config.json max_cycle; omitted uses its value.")
    parser.add_argument(
        "--painn-grid-chunk-size", type=int, default=0,
        help="Maximum PaiNN grid points per derivative batch; 0 selects adaptively.",
    )
    parser.add_argument(
        "--painn-derivative", choices=("autograd", "hybrid7"), default="hybrid7",
    )
    parser.add_argument("--painn-fd-step", type=float, default=0.04)
    parser.add_argument(
        "--max-mols", type=int, default=None,
        help="Evaluate only the first N saved test IDs (useful for smoke tests).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Skip existing CSV rows.")
    mode.add_argument("--overwrite", action="store_true", help="Replace an existing CSV.")
    parser.add_argument(
        "--fail-fast", action="store_true",
        help="Stop immediately if model inference or SCF fails for a molecule.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {args.dataset_dir}")
    if ((args.guess_grid_level is not None and args.guess_grid_level < 0)
            or (args.scf_grid_level is not None and args.scf_grid_level < 0)):
        raise ValueError("Grid levels must be non-negative")
    if args.conv_tol is not None and args.conv_tol <= 0.0:
        raise ValueError("--conv-tol must be positive")
    if args.max_cycle is not None and args.max_cycle <= 0:
        raise ValueError("--max-cycle must be positive")
    if args.painn_grid_chunk_size < 0:
        raise ValueError("--painn-grid-chunk-size must be non-negative")
    if args.painn_fd_step <= 0.0:
        raise ValueError("--painn-fd-step must be positive")
    if args.model != "painn" and args.painn_derivative != "autograd":
        raise ValueError("--painn-derivative hybrid7 is only available for PaiNN")


def existing_ids(path: Path) -> set[str]:
    """Validate an existing output and return the IDs already recorded."""
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(
                f"Cannot resume {path}: CSV columns do not match this script's schema"
            )
        ids = [row["dataset_id"] for row in reader]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Cannot resume {path}: empty or duplicate dataset_id values")
    return set(ids)


def prepare_output(path: Path, resume: bool, overwrite: bool) -> set[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_rows = path.is_file() and path.stat().st_size > 0
    if has_rows and resume:
        return existing_ids(path)
    if has_rows and not overwrite:
        raise FileExistsError(f"Output exists: {path}. Pass --resume or --overwrite.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
    return set()


def append_row(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)
        handle.flush()


def _normalise_auxbasis(value: Any) -> str | None:
    """Treat empty HDF5/JSON auxiliary-basis values as PySCF's default."""
    if value is None or str(value).strip() == "":
        return None
    return str(value)


def _require_matching_setting(
    args: argparse.Namespace, config: dict[str, Any], argument: str, config_key: str
) -> None:
    """Adopt a reference setting or reject an explicit incompatible override."""
    if config_key not in config:
        raise KeyError(f"Reference run_config.json has no required key: {config_key}")
    reference = config[config_key]
    if config_key == "auxbasis":
        reference = _normalise_auxbasis(reference)
        supplied = _normalise_auxbasis(getattr(args, argument))
    else:
        supplied = getattr(args, argument)
    if supplied is None:
        setattr(args, argument, reference)
        return
    if isinstance(reference, float):
        matches = bool(np.isclose(float(supplied), reference, rtol=0.0, atol=1e-15))
    else:
        matches = str(supplied).lower() == str(reference).lower()
    if not matches:
        raise ValueError(
            f"--{argument.replace('_', '-')}={supplied!r} disagrees with "
            f"reference run_config.json {config_key}={reference!r}"
        )
    setattr(args, argument, reference)


def apply_reference_config(args: argparse.Namespace, config_path: Path) -> dict[str, Any]:
    """Load and enforce the SCF settings used to generate the dataset DMs."""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid reference config JSON: {config_path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Reference config must contain a JSON object: {config_path}")
    for required_key in ("basis", "charge", "spin", "cartesian"):
        if required_key not in config:
            raise KeyError(
                f"Reference run_config.json has no required key: {required_key}"
            )

    _require_matching_setting(args, config, "xc", "xc")
    _require_matching_setting(args, config, "scf_grid_level", "grids_level")
    _require_matching_setting(args, config, "conv_tol", "conv_tol")
    _require_matching_setting(args, config, "max_cycle", "max_cycle")
    _require_matching_setting(args, config, "auxbasis", "auxbasis")
    if args.scf_grid_level is None:
        raise ValueError(
            "Reference grids_level is unset; pass a concrete --scf-grid-level and "
            "regenerate/verify the reference configuration before comparing cycles"
        )
    if args.guess_grid_level < 0 or args.scf_grid_level < 0:
        raise ValueError("Reference grids_level must be non-negative")
    if args.conv_tol <= 0.0 or args.max_cycle <= 0:
        raise ValueError("Reference conv_tol and max_cycle must be positive")
    if config.get("backend") not in (None, "gpu"):
        raise ValueError(
            f"Reference data were generated with backend={config['backend']!r}, "
            "but this evaluator requires the GPU4PySCF GPU backend"
        )
    return config


def load_reference_summary(path: Path, test_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Map saved test IDs to their reference MINAO SCF records.

    The original generator writes bare molecule IDs (for example ``gdb_1``)
    in summary.jsonl, whereas the training split stores ``shard.h5::gdb_1``.
    Both forms are accepted, but an ambiguous bare-ID match is rejected.
    """
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
            if not isinstance(record, dict) or not record.get("dataset_id"):
                raise ValueError(f"Missing dataset_id on {path}:{line_number}")
            dataset_id = str(record["dataset_id"])
            if dataset_id in records:
                raise ValueError(f"Duplicate dataset_id {dataset_id!r} in {path}")
            records[dataset_id] = record

    resolved: dict[str, dict[str, Any]] = {}
    for test_id in test_ids:
        if test_id in records:
            resolved[test_id] = records[test_id]
            continue
        molecule_id = test_id.split("::", 1)[-1]
        matches = [record for identifier, record in records.items() if identifier == molecule_id]
        if len(matches) != 1:
            raise KeyError(
                f"Could not uniquely match test ID {test_id!r} to a dataset_id in {path}"
            )
        resolved[test_id] = matches[0]
    return resolved


def reference_uses_newton(record: dict[str, Any]) -> bool:
    """Recognise Newton/SOSCF-repaired entries in QM9/VQM24 summaries.

    The reference SCF for some molecules did not converge with the plain
    DIIS cycle and was repaired with a second-order SCF (SOSCF/Newton)
    step applied to an existing density matrix. The repair script flags
    such entries with a ``repair_method`` field whose value contains
    ``soscf`` (e.g. ``soscf_from_existing_dm``), alongside the companion
    ``repair_backend`` / ``repaired_at`` / ``repair_dataset`` fields. A
    record is treated as Newton-repaired when any of these repair markers
    is present and truthy, or when an explicit ``newton_solver`` /
    ``soscf`` annotation is set.
    """
    newton_like_keys = ("repair_method", "repair_backend", "repaired_at",
                        "repair_dataset", "newton_solver", "soscf", "newton")
    for key, value in record.items():
        normalised = str(key).lower().replace("-", "_")
        if normalised in newton_like_keys:
            if isinstance(value, str):
                if value.strip().lower() in {"", "0", "false", "none", "no"}:
                    continue
            elif not value:
                continue
        else:
            continue
        # ``repair_method`` carries the actual solver name; only SOSCF/Newton
        # repairs count here (other hypothetical repair backends would not).
        if normalised == "repair_method":
            if "soscf" in str(value).lower() or "newton" in str(value).lower():
                return True
            continue
        return True
    return False


def reference_iterations(record: dict[str, Any]) -> int | None:
    for key in ("niter", "scf_iterations", "iterations", "cycles"):
        value = record.get(key)
        if value is not None:
            count = int(value)
            if count < 0:
                return None
            return count
    return None


def tracked_scf_iterations(mf: Any) -> None:
    """Count SCF cycles without relying on a GPU4PySCF private attribute."""
    mf._model_guess_cycles = 0
    old_callback = mf.callback

    def callback(envs: dict[str, Any]) -> None:
        cycle = envs.get("cycle")
        if isinstance(cycle, (int, np.integer)) and cycle >= 0:
            mf._model_guess_cycles = max(mf._model_guess_cycles, int(cycle) + 1)
        else:
            mf._model_guess_cycles += 1
        if old_callback is not None:
            old_callback(envs)

    mf.callback = callback


def get_scf_iterations(mf: Any) -> int:
    """Return callback-tracked iterations, with PySCF's cycle value as fallback."""
    tracked = int(getattr(mf, "_model_guess_cycles", 0))
    if tracked:
        return tracked
    for attribute in ("cycles", "cycle", "niter"):
        value = getattr(mf, attribute, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return 0


def require_closed_shell(mol: Any, dataset_id: str) -> None:
    """The model-to-dm path uses restricted orbitals and cannot handle radicals."""
    if mol.spin != 0 or mol.nelectron % 2:
        raise ValueError(
            f"{dataset_id} is open-shell (spin={mol.spin}, nelectron={mol.nelectron}); "
            "the learned density-matrix initializer currently supports closed-shell RKS only"
        )


def run_gpu_scf(mol: Any, dm0: np.ndarray, args: argparse.Namespace) -> tuple[bool, int, float, float]:
    """Mirror the dataset generator's density-fitted GPU4PySCF RKS setup."""
    from gpu4pyscf.dft import rks

    mf = rks.RKS(mol, xc=args.xc)
    if args.auxbasis is None:
        mf = mf.density_fit()
    else:
        mf = mf.density_fit(auxbasis=args.auxbasis)
    mf.grids.level = args.scf_grid_level
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    tracked_scf_iterations(mf)

    start = time.perf_counter()
    energy = mf.kernel(dm0=dm0)
    elapsed = time.perf_counter() - start
    energy = energy.get() if hasattr(energy, "get") else energy
    return bool(mf.converged), get_scf_iterations(mf), float(energy), elapsed


def summarize(path: Path) -> dict[str, Any]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    succeeded = [row for row in rows if row["status"] == "ok"]
    converged = [row for row in succeeded if row["scf_converged"] == "True"]
    failed_scf = [row for row in succeeded if row["scf_converged"] == "False"]
    ric_rows = [row for row in succeeded if row["comparison"] == "ric"]
    newton_helped = [
        row for row in succeeded if row["comparison"] == "model_converged_avoids_newton"
    ]
    summary: dict[str, Any] = {
        "n_molecules": len(rows),
        "n_completed_scf_runs": len(succeeded),
        "n_scf_converged": len(converged),
        "n_model_scf_failed": len(failed_scf),
        "n_model_execution_errors": len(rows) - len(succeeded),
        "n_ric": len(ric_rows),
        "n_model_converged_avoids_newton": len(newton_helped),
    }
    if succeeded:
        summary["mean_scf_iterations"] = float(
            np.mean([int(row["scf_iterations"]) for row in succeeded])
        )
        summary["median_scf_iterations"] = float(
            np.median([int(row["scf_iterations"]) for row in succeeded])
        )
    if ric_rows:
        rics = [float(row["ric"]) for row in ric_rows]
        summary["mean_ric"] = float(np.mean(rics))
        summary["median_ric"] = float(np.median(rics))
    return summary


def main() -> None:
    args = parse_args()
    validate_args(args)

    # Defer these imports so --help works on machines lacking CUDA/GPU4PySCF.
    import torch
    from evaluate_scf_speedup import (
        PROJECT_DIRS,
        load_core_density_parameters,
        load_selected_model,
        resolve_checkpoint,
    )
    from evaluate_test_density_errors import iter_saved_test_molecules, load_test_ids
    from model_density_matrix import predict_density_and_dm

    requested_device = torch.device(args.device)
    if requested_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "This evaluator requires a CUDA device for GPU4PySCF; pass a usable --device cuda:N"
        )
    device = torch.device(f"cuda:{requested_device.index or 0}")
    torch.cuda.set_device(device)
    try:
        import gpu4pyscf  # noqa: F401  # Verify the required GPU backend early.
        import cupy as cp
    except ImportError as exc:
        raise ImportError("GPU4PySCF is required; install gpu4pyscf in this environment") from exc
    cp.cuda.Device(device.index).use()

    project_dir = PROJECT_DIRS[(args.model, args.dataset)]
    split_path = args.data_split or project_dir / "training_results" / "data_split.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Saved test split not found: {split_path}")
    test_ids = load_test_ids(split_path)
    if args.max_mols is not None:
        if args.max_mols <= 0:
            raise ValueError("--max-mols must be positive")
        test_ids = test_ids[:args.max_mols]

    reference_summary_path = args.reference_summary or args.dataset_dir / "summary.jsonl"
    reference_config_path = args.reference_config or args.dataset_dir / "run_config.json"
    if not reference_summary_path.is_file():
        raise FileNotFoundError(f"Reference summary.jsonl not found: {reference_summary_path}")
    if not reference_config_path.is_file():
        raise FileNotFoundError(f"Reference run_config.json not found: {reference_config_path}")
    reference_config = apply_reference_config(args, reference_config_path)
    reference_records = load_reference_summary(reference_summary_path, test_ids)
    for dataset_id, record in reference_records.items():
        if not reference_uses_newton(record):
            niter = reference_iterations(record)
            if niter is None or niter <= 0:
                raise ValueError(
                    f"Reference MINAO niter for {dataset_id!r} is missing or non-positive; "
                    "cannot calculate RIC"
                )

    output_path = args.output or (
        DEFAULT_RESULTS_DIR / f"{args.model}_{args.dataset}_test_scf_iterations.csv"
    )
    if output_path.suffix.lower() != ".csv":
        raise ValueError("--output must have a .csv suffix")
    summary_path = args.summary_output or output_path.with_suffix(".summary.json")
    completed = prepare_output(output_path, args.resume, args.overwrite)
    extras = completed - set(test_ids)
    if extras:
        raise ValueError("Existing output has rows outside the requested saved test split; use --overwrite")

    checkpoint = resolve_checkpoint(project_dir, args.checkpoint)
    params = load_core_density_parameters(project_dir)
    model = load_selected_model(args.model, project_dir, params, checkpoint, device, lebedev_order=11)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    pending_ids = [dataset_id for dataset_id in test_ids if dataset_id not in completed]
    print(
        f"Evaluating {len(pending_ids)} test molecules ({len(completed)} already recorded) "
        f"with {args.model}/{args.dataset} on {device}"
    )
    for sequence, molecule in enumerate(
        iter_saved_test_molecules(
            args.dataset_dir, pending_ids,
            cartesian=bool(reference_config.get("cartesian", False)),
        ),
        start=1,
    ):
        dataset_id = molecule["dataset_id"]
        mol = molecule["mol"]
        reference_record = reference_records[dataset_id]
        reference_newton = reference_uses_newton(reference_record)
        reference_niter = reference_iterations(reference_record)
        row: dict[str, Any] = {
            "dataset_id": dataset_id,
            "model": args.model,
            "dataset": args.dataset,
            "checkpoint": str(checkpoint),
            "basis": molecule["basis"],
            "xc": args.xc,
            "guess_grid_level": args.guess_grid_level,
            "scf_grid_level": args.scf_grid_level,
            "auxbasis": args.auxbasis or "",
            "reference_niter": "" if reference_niter is None else reference_niter,
            "reference_used_newton": str(reference_newton),
            "ric": "",
            "comparison": "",
            "scf_converged": "",
            "scf_iterations": "",
            "scf_energy_hartree": "",
            "guess_seconds": "",
            "scf_seconds": "",
            "total_seconds": "",
            "status": "error",
            "error": "",
        }
        started = time.perf_counter()
        try:
            if str(molecule["basis"]).lower() != str(reference_config.get("basis", "")).lower():
                raise ValueError(
                    f"HDF5 basis={molecule['basis']!r} disagrees with reference "
                    f"run_config basis={reference_config.get('basis')!r}"
                )
            for setting in ("charge", "spin"):
                if setting in reference_config and int(molecule[setting]) != int(reference_config[setting]):
                    raise ValueError(
                        f"HDF5 {setting}={molecule[setting]} disagrees with reference "
                        f"run_config {setting}={reference_config[setting]}"
                    )
            require_closed_shell(mol, dataset_id)
            guess_started = time.perf_counter()
            prediction = predict_density_and_dm(
                args.model, model, mol, params,
                device=device,
                grid_level=args.guess_grid_level,
                chunk_size=args.painn_grid_chunk_size,
                xc=args.xc,
                painn_derivative=args.painn_derivative,
                painn_fd_step=args.painn_fd_step,
                painn_report_chunks=False,
            )
            dm0 = np.asarray(prediction[5], dtype=np.float64)
            guess_seconds = time.perf_counter() - guess_started
            if dm0.shape != (mol.nao_nr(), mol.nao_nr()):
                raise ValueError(
                    f"Model dm0 shape {dm0.shape} does not match AO dimension {mol.nao_nr()}"
                )
            if not np.all(np.isfinite(dm0)):
                raise ValueError("Model dm0 contains NaN or infinity")

            scf_converged, cycles, energy, scf_seconds = run_gpu_scf(mol, dm0, args)
            if not scf_converged:
                comparison = "model_scf_failed"
            elif reference_newton:
                comparison = "model_converged_avoids_newton"
            else:
                comparison = "ric"
                row["ric"] = f"{cycles / reference_niter:.16g}"
            row.update(
                {
                    "scf_converged": str(scf_converged),
                    "scf_iterations": cycles,
                    "scf_energy_hartree": f"{energy:.16g}",
                    "guess_seconds": f"{guess_seconds:.6f}",
                    "scf_seconds": f"{scf_seconds:.6f}",
                    "total_seconds": f"{time.perf_counter() - started:.6f}",
                    "status": "ok",
                    "comparison": comparison,
                }
            )
            print(
                f"[{len(completed) + sequence}/{len(test_ids)}] {dataset_id}: "
                f"cycles={cycles}, converged={scf_converged}, comparison={comparison}, "
                f"RIC={row['ric'] or 'N/A'}, E={energy:.10f} Ha"
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}".replace("\n", " ")
            row["total_seconds"] = f"{time.perf_counter() - started:.6f}"
            print(f"[{len(completed) + sequence}/{len(test_ids)}] {dataset_id}: ERROR {row['error']}")
            if args.fail_fast:
                append_row(output_path, row)
                raise
        finally:
            # CuPy is used by the model-to-dm conversion; release per-molecule buffers.
            cp.get_default_memory_pool().free_all_blocks()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        append_row(output_path, row)

    summary = summarize(output_path)
    summary.update(
        {
            "model": args.model,
            "dataset": args.dataset,
            "checkpoint": str(checkpoint),
            "data_split": str(split_path),
            "reference_summary": str(reference_summary_path),
            "reference_config": str(reference_config_path),
            "reference_scf_settings": {
                key: reference_config.get(key)
                for key in ("basis", "xc", "auxbasis", "grids_level", "conv_tol", "max_cycle", "cartesian")
            },
            "per_molecule_results": str(output_path),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote per-molecule SCF results: {output_path}")
    print(f"Wrote summary: {summary_path}")
    print(
        f"SCF: {summary['n_scf_converged']}/{summary['n_completed_scf_runs']} completed runs converged; "
        f"model SCF failures={summary['n_model_scf_failed']}"
    )
    if "mean_scf_iterations" in summary:
        print(f"Mean SCF iterations: {summary['mean_scf_iterations']:.3f}")
    if "mean_ric" in summary:
        print(f"Mean RIC: {summary['mean_ric']:.6f}")


if __name__ == "__main__":
    main()
