#!/usr/bin/env python
"""Save per-molecule density errors for a trained test-set model.

The training scripts report only test-set averages.  This utility reuses the
same saved test split, dataset implementation, batching and density inference
to produce one analysis-ready CSV row per molecule.

Examples
--------
python scripts/evaluate_test_density_errors.py \
    --model painn --dataset qm9 \
    --dataset-dir /path/to/qm9_pbe_def2svp_dm_h5 \
    --checkpoint training_results/best_model.pth

python scripts/evaluate_test_density_errors.py \
    --model painn --dataset vqm24 \
    --dataset-dir /path/to/vqm24_pbe_def2svp_dm_h5 \
    --resume

The per-molecule metrics exactly follow the training evaluation:

* ``mae``: mean absolute error over grid points;
* ``rmse``: root mean squared error over grid points;
* ``nmae``: ``sum(w * |rho_ref - rho_pred|) / sum(w * |rho_ref|)``.

The CSV is flushed after every molecule.  Use ``--resume`` after an interrupted
run; previously recorded ``dataset_id`` values are skipped.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "test_scripts" / "results"
CSV_FIELDS = (
    "dataset_id",
    "model",
    "dataset",
    "checkpoint",
    "n_grid_points",
    "mae",
    "rmse",
    "nmae",
    "weighted_absolute_error",
    "reference_density_integral",
)


@dataclass(frozen=True)
class DensityMetrics:
    """Metrics retained for one test-set molecule."""

    mae: float
    rmse: float
    nmae: float
    n_grid_points: int
    weighted_absolute_error: float
    reference_density_integral: float


def import_project_module(project_dir: Path, module_stem: str, module_name: str):
    """Import one project-local module without depending on the current directory."""
    module_path = project_dir / f"{module_stem}.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Missing project module: {module_path}")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_training_interfaces(project_dir: Path):
    """Load the exact dataset, collation and prediction functions used in training."""
    dataset_module = import_project_module(
        project_dir, "load_dataset", f"_density_metrics_{project_dir.name}_dataset"
    )

    # PaiNN train.py imports ``load_dataset`` by its historical top-level name.
    # Registering this already-loaded module avoids a second, potentially
    # different project import and makes both model families use one interface.
    sys.modules["load_dataset"] = dataset_module
    sys.path.insert(0, str(project_dir))
    try:
        train_module = import_project_module(
            project_dir, "train", f"_density_metrics_{project_dir.name}_train"
        )
    finally:
        sys.path.pop(0)

    required = ("collate_graphs",)
    missing = [name for name in required if not hasattr(train_module, name)]
    if missing:
        raise AttributeError(
            f"Training module {project_dir} does not expose: {', '.join(missing)}"
        )
    if not hasattr(dataset_module, "MemoryDensityMatrixDataset"):
        raise AttributeError(f"Dataset module {project_dir} lacks MemoryDensityMatrixDataset")
    return dataset_module, train_module


def load_test_ids(data_split_path: Path) -> list[str]:
    """Read and validate the fixed test IDs saved by training."""
    with data_split_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    test_ids = payload.get("test_ids")
    if not isinstance(test_ids, list) or not test_ids:
        raise ValueError(f"{data_split_path} must contain a non-empty test_ids list")
    if any(not isinstance(dataset_id, str) or not dataset_id for dataset_id in test_ids):
        raise ValueError(f"{data_split_path} contains an invalid test dataset_id")
    if len(test_ids) != len(set(test_ids)):
        raise ValueError(f"{data_split_path} contains duplicate test dataset_id values")
    return test_ids


def _decode_hdf_text(value: object) -> str:
    """Convert HDF5 string values without changing their stored content."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("utf-8")
    return str(value)


def _build_atom_edges(coords_bohr: np.ndarray, r_cut: float = 9.448630623) -> np.ndarray:
    """Build the same bidirectional atom graph used by the training loaders."""
    displacement = coords_bohr[:, None, :] - coords_bohr[None, :, :]
    distance_sq = np.sum(displacement * displacement, axis=-1)
    pairs = np.argwhere(np.triu(distance_sq < r_cut * r_cut, k=1)).astype(
        np.int64, copy=False
    )
    if pairs.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    return np.concatenate((pairs, pairs[:, [1, 0]]), axis=0).T


def iter_saved_test_molecules(
    dataset_dir: Path, test_ids: Iterable[str], cartesian: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield only saved test molecules, in test-ID order, one at a time.

    This deliberately avoids ``load_all_molecules()``: no non-test molecule is
    read from HDF5 or converted into a PySCF object.
    """
    import h5py
    from pyscf import gto

    open_shards: dict[str, Any] = {}
    try:
        for dataset_id in test_ids:
            try:
                shard_name, molecule_id = dataset_id.split("::", 1)
            except ValueError as exc:
                raise ValueError(f"Invalid test dataset_id: {dataset_id!r}") from exc
            if shard_name not in open_shards:
                shard_path = dataset_dir / "shards" / shard_name
                if not shard_path.is_file():
                    shard_path = dataset_dir / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(
                        f"Shard for test molecule {dataset_id!r} was not found: {shard_path}"
                    )
                open_shards[shard_name] = h5py.File(shard_path, "r")

            group = open_shards[shard_name]["molecules"][molecule_id]
            coords_angstrom = np.asarray(group["coords"][...], dtype=np.float64)
            symbols = [_decode_hdf_text(value) for value in group["symbols"][...]]
            basis = _decode_hdf_text(group.attrs.get("basis", "def2-svp"))
            charge = int(group.attrs.get("charge", 0))
            spin = int(group.attrs.get("spin", 0))
            atom = "\n".join(
                f"{symbol} {coord[0]} {coord[1]} {coord[2]}"
                for symbol, coord in zip(symbols, coords_angstrom)
            )
            mol = gto.M(
                atom=atom,
                basis=basis,
                charge=charge,
                spin=spin,
                unit="Angstrom",
                verbose=0,
                cart=cartesian,
            )
            if "dm_triu" in group:
                density_matrix = {
                    "dm_triu": np.asarray(group["dm_triu"][...]),
                    "dm_shape": tuple(int(value) for value in group.attrs["dm_shape"]),
                }
            elif "dm" in group:
                density_matrix = {"dm": np.asarray(group["dm"][...])}
            else:
                raise KeyError(f"{dataset_id!r} has neither dm nor dm_triu")

            yield {
                "dataset_id": dataset_id,
                "symbols": symbols,
                "coords": coords_angstrom,
                "charge": charge,
                "spin": spin,
                "basis": basis,
                "mol": mol,
                "edge_index": _build_atom_edges(mol.atom_coords()),
                **density_matrix,
            }
    finally:
        for shard in open_shards.values():
            shard.close()


def resolve_device(value: str):
    """Return a usable torch device, accepting ``auto`` as a portable default."""
    import torch

    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device requests CUDA, but CUDA is unavailable")
    return device


def _prediction_for_batch(model_name: str, model: Any, train_module: Any, batch: dict):
    """Run the published PaiNN model using its training-time density path."""
    if model_name != "painn":
        raise ValueError("This repository publishes PaiNN models only.")
    return train_module.predict_density(model, batch, is_training=False)

def evaluate_molecule(
    molecule: dict[str, Any],
    dataset_class: Any,
    train_module: Any,
    model_name: str,
    model: Any,
    device: Any,
    micro_batch_size: int,
) -> DensityMetrics:
    """Compute training-consistent MAE, RMSE and NMAE for one molecule."""
    import torch

    evaluated = dataset_class([molecule], is_training=False)[0]
    num_grid = int(evaluated["grid_coords"].shape[0])
    weighted_absolute_error = 0.0
    reference_density_integral = 0.0
    absolute_error = 0.0
    squared_error = 0.0
    point_count = 0

    for start in range(0, num_grid, micro_batch_size):
        stop = min(start + micro_batch_size, num_grid)
        chunk = {
            "charges": evaluated["charges"],
            "coords": evaluated["coords"],
            "grid_coords": evaluated["grid_coords"][start:stop],
            "grid_weights": evaluated["grid_weights"][start:stop],
            "density_grids": evaluated["density_grids"][start:stop],
            "edge_index": evaluated["edge_index"],
        }
        batch = train_module.collate_graphs([chunk], device)
        prediction = _prediction_for_batch(model_name, model, train_module, batch)
        target = batch["density_grids"]
        weights = batch["grid_weights"]
        difference = target - prediction
        absolute_difference = difference.abs()

        weighted_absolute_error += torch.sum(absolute_difference * weights).item()
        reference_density_integral += torch.sum(target.abs() * weights).item()
        absolute_error += torch.sum(absolute_difference).item()
        squared_error += torch.sum(difference.square()).item()
        point_count += difference.numel()

        del batch, prediction, target, weights, difference, absolute_difference

    if point_count == 0:
        raise ValueError(f"{molecule['dataset_id']} has no density-grid points")
    eps = 1e-12
    return DensityMetrics(
        mae=absolute_error / point_count,
        rmse=(squared_error / point_count) ** 0.5,
        nmae=weighted_absolute_error / max(reference_density_integral, eps),
        n_grid_points=point_count,
        weighted_absolute_error=weighted_absolute_error,
        reference_density_integral=reference_density_integral,
    )


def load_completed_ids(output_path: Path) -> set[str]:
    """Read completed rows for safe sequential resume."""
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return set()
    with output_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(
                f"Cannot resume {output_path}: expected columns {list(CSV_FIELDS)}"
            )
        completed = [row["dataset_id"] for row in reader]
    if any(not dataset_id for dataset_id in completed):
        raise ValueError(f"Cannot resume {output_path}: an empty dataset_id was found")
    if len(completed) != len(set(completed)):
        raise ValueError(f"Cannot resume {output_path}: duplicate dataset_id values found")
    return set(completed)


def prepare_output(output_path: Path, resume: bool, overwrite: bool) -> set[str]:
    """Create the CSV header or return the completed IDs when resuming."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exists = output_path.exists() and output_path.stat().st_size > 0
    if exists and resume:
        return load_completed_ids(output_path)
    if exists and not overwrite:
        raise FileExistsError(
            f"Output exists: {output_path}. Pass --resume or --overwrite."
        )
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()
    return set()


def append_row(output_path: Path, row: dict[str, object]) -> None:
    """Append one durable CSV row so interrupted runs remain resumable."""
    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writerow(row)
        handle.flush()


def summary_from_csv(output_path: Path) -> dict[str, object]:
    """Return unweighted molecule means, matching the training test summary."""
    with output_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No metric rows were written to {output_path}")
    return {
        "n_molecules": len(rows),
        "mean_mae": float(np.mean([float(row["mae"]) for row in rows])),
        "mean_rmse": float(np.mean([float(row["rmse"]) for row in rows])),
        "mean_nmae": float(np.mean([float(row["nmae"]) for row in rows])),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save per-molecule MAE, RMSE and NMAE on a saved test split"
    )
    parser.add_argument("--model", required=True, choices=("painn",))
    parser.add_argument("--dataset", required=True, choices=("qm9", "vqm24"))
    parser.add_argument(
        "--dataset-dir", required=True, type=Path,
        help="Directory containing the HDF5 dataset shards used in training",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Checkpoint path within the selected model project (default: auto-discover)",
    )
    parser.add_argument(
        "--data-split", type=Path, default=None,
        help="Saved data_split.json; defaults to the selected project's training_results file",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Per-molecule CSV path; defaults under scripts/results",
    )
    parser.add_argument(
        "--summary-output", type=Path, default=None,
        help="Optional JSON test-summary path; defaults beside --output",
    )
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, cuda, or cuda:N (default: auto)")
    parser.add_argument(
        "--micro-batch-size", type=int, default=5000,
        help="Density-grid points per inference chunk (default: 5000)",
    )
    parser.add_argument(
        "--max-mols", type=int, default=None,
        help="Limit the saved test-ID order for a smoke test",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Skip rows already in --output")
    mode.add_argument("--overwrite", action="store_true", help="Replace an existing --output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.micro_batch_size <= 0:
        raise ValueError("--micro-batch-size must be positive")
    if args.max_mols is not None and args.max_mols <= 0:
        raise ValueError("--max-mols must be positive")
    if not args.dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {args.dataset_dir}")

    # Importing this shared module is intentionally deferred: --help remains
    # usable on systems that do not have the inference stack installed.
    from evaluate_scf_speedup import (
        PROJECT_DIRS,
        load_core_density_parameters,
        load_selected_model,
        resolve_checkpoint,
    )

    project_dir = PROJECT_DIRS[(args.model, args.dataset)]
    data_split_path = args.data_split or project_dir / "training_results" / "data_split.json"
    if not data_split_path.is_file():
        raise FileNotFoundError(
            f"Saved test split not found: {data_split_path}. Pass --data-split explicitly."
        )
    output_path = args.output or (
        DEFAULT_RESULTS_DIR / f"{args.model}_{args.dataset}_test_density_errors.csv"
    )
    if output_path.suffix.lower() != ".csv":
        raise ValueError("--output must use a .csv extension")
    summary_path = args.summary_output or output_path.with_suffix(".summary.json")

    test_ids = load_test_ids(data_split_path)
    if args.max_mols is not None:
        test_ids = test_ids[: args.max_mols]
    completed_ids = prepare_output(output_path, args.resume, args.overwrite)
    unknown_completed = completed_ids - set(test_ids)
    if unknown_completed:
        raise ValueError(
            f"{output_path} contains rows outside this requested test subset; use --overwrite"
        )

    device = resolve_device(args.device)
    dataset_module, train_module = load_training_interfaces(project_dir)
    pending_test_ids = [
        dataset_id for dataset_id in test_ids if dataset_id not in completed_ids
    ]
    checkpoint_path = resolve_checkpoint(project_dir, args.checkpoint)
    core_parameters = load_core_density_parameters(project_dir)
    model = load_selected_model(
        args.model, project_dir, core_parameters, checkpoint_path, device, lebedev_order=11
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    print(
        f"Evaluating {len(pending_test_ids)} pending molecules "
        f"({len(completed_ids)} already saved) on {device}"
    )
    dataset_class = dataset_module.MemoryDensityMatrixDataset
    for index, molecule in enumerate(
        iter_saved_test_molecules(args.dataset_dir, pending_test_ids), start=1
    ):
        metrics = evaluate_molecule(
            molecule=molecule,
            dataset_class=dataset_class,
            train_module=train_module,
            model_name=args.model,
            model=model,
            device=device,
            micro_batch_size=args.micro_batch_size,
        )
        row = {
            "dataset_id": molecule["dataset_id"],
            "model": args.model,
            "dataset": args.dataset,
            "checkpoint": str(checkpoint_path),
            "n_grid_points": metrics.n_grid_points,
            "mae": f"{metrics.mae:.16g}",
            "rmse": f"{metrics.rmse:.16g}",
            "nmae": f"{metrics.nmae:.16g}",
            "weighted_absolute_error": f"{metrics.weighted_absolute_error:.16g}",
            "reference_density_integral": f"{metrics.reference_density_integral:.16g}",
        }
        append_row(output_path, row)
        print(
            f"[{len(completed_ids) + index}/{len(test_ids)}] "
            f"{molecule['dataset_id']}: MAE={metrics.mae:.6e}, "
            f"RMSE={metrics.rmse:.6e}, NMAE={metrics.nmae:.6e}"
        )

    summary = summary_from_csv(output_path)
    summary.update(
        {
            "model": args.model,
            "dataset": args.dataset,
            "checkpoint": str(checkpoint_path),
            "data_split": str(data_split_path),
            "per_molecule_metrics": str(output_path),
        }
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote per-molecule metrics: {output_path}")
    print(f"Wrote aggregate summary: {summary_path}")
    print(
        "Mean test metrics: "
        f"MAE={summary['mean_mae']:.6e}, RMSE={summary['mean_rmse']:.6e}, "
        f"NMAE={summary['mean_nmae']:.6e}"
    )


if __name__ == "__main__":
    main()
