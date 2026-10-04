import os

# Limit each DataLoader worker before importing NumPy, PyTorch, or PySCF.
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

from pathlib import Path

import argparse
import json
import math
import random
from glob import glob

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from load_dataset import MemoryDensityMatrixDataset, load_all_molecules
from painn import DeepHartree
from scheduler import PowerDecayScheduler


VQM24_ATOMIC_NUMBERS = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
}
R_CUT_BOHR = 9.448630623  # 5 Angstrom, matching the VQM24 NequIP project.
EARLY_STOPPING_PATIENCE = 100_000


def compute_r2_score_torch(y_true, y_pred):
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-12)


def raw_grid_l1_loss(
    prediction,
    target,
    weights,
    grid_batch,
    full_grid_counts,
    sample_counts,
):
    """Match NequIP's per-molecule, unnormalised weighted L1 loss."""
    if prediction.shape != target.shape or prediction.shape != weights.shape:
        raise ValueError("Prediction, target, and weights must be aligned")
    molecule_count = full_grid_counts.numel()
    if (
        sample_counts.shape != full_grid_counts.shape
        or molecule_count == 0
        or torch.any(sample_counts <= 0)
        or torch.any(full_grid_counts < sample_counts)
    ):
        raise ValueError("Invalid full/sample grid counts")
    point_loss = weights.abs().to(prediction.dtype) * (prediction - target).abs()
    per_molecule_sample_sum = point_loss.new_zeros(molecule_count).scatter_add_(
        0, grid_batch, point_loss
    )
    per_molecule = (
        full_grid_counts.to(prediction.dtype)
        / sample_counts.to(prediction.dtype)
        * per_molecule_sample_sum
    )
    if not torch.isfinite(per_molecule).all():
        raise FloatingPointError("Grid training loss is NaN or infinity")
    return per_molecule.mean(), per_molecule


def load_erf_parameters(params_dir=None):
    base_dir = params_dir or os.path.join(
        os.path.dirname(__file__), "core_density_fitting"
    )
    base_dir = os.path.abspath(base_dir)
    files = sorted(glob(os.path.join(base_dir, "gaussian_params_*.json")))
    print(f"Searching for Gaussian parameters in: {base_dir}")

    params = {}
    for file_path in files:
        symbol = os.path.splitext(os.path.basename(file_path))[0].split("_")[-1]
        atomic_number = VQM24_ATOMIC_NUMBERS.get(symbol)
        if atomic_number is None:
            continue

        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if "Q" not in data or "sigma" not in data:
            raise KeyError(f"{file_path} must contain Q and sigma")

        q = np.asarray(data["Q"], dtype=np.float64)
        sigma = np.asarray(data["sigma"], dtype=np.float64)
        if q.ndim != 1 or q.size == 0 or q.shape != sigma.shape:
            raise ValueError(
                f"{file_path} has invalid Gaussian arrays: Q={q.shape}, sigma={sigma.shape}"
            )
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(sigma)):
            raise ValueError(f"{file_path} contains non-finite Gaussian parameters")
        if np.any(sigma <= 0):
            raise ValueError(f"{file_path} contains non-positive Gaussian widths")

        params[atomic_number] = {"Q": q.tolist(), "sigma": sigma.tolist()}
        print(
            f"  Loaded Z={atomic_number} ({symbol}) with {q.size} fixed Gaussian components"
        )

    missing = sorted(set(VQM24_ATOMIC_NUMBERS.values()) - set(params))
    if missing:
        raise FileNotFoundError(
            f"Missing fixed Gaussian parameters for atomic numbers {missing} in {base_dir}"
        )
    return params


def collate_fn(batch):
    return batch


def build_grid_edge_index(grid_coords, atom_coords, r_cut=R_CUT_BOHR):
    distance_sq = (
        grid_coords.unsqueeze(1) - atom_coords.unsqueeze(0)
    ).square().sum(dim=-1)
    grid_indices, atom_indices = torch.where(distance_sq < r_cut * r_cut)
    if grid_indices.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.stack((grid_indices, atom_indices), dim=0).long()


def collate_graphs_cpu(batch):
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    xs, hs, grid_coords, densities, grid_weights = [], [], [], [], []
    full_grid_counts, sample_counts = [], []
    edge_indices, grid_edge_indices = [], []
    node_batches, grid_batches = [], []
    node_offset = 0
    grid_offset = 0

    for graph_index, molecule in enumerate(batch):
        charges = molecule["charges"].to(dtype=torch.float32)
        coords = molecule["coords"].to(dtype=torch.float32)
        grids = molecule["grid_coords"].to(dtype=torch.float32)
        num_atoms = charges.shape[0]

        atom_edges = molecule["edge_index"].to(dtype=torch.long)
        grid_edges = build_grid_edge_index(grids, coords)
        edge_indices.append(atom_edges + node_offset)
        grid_edge_indices.append(
            torch.stack(
                (grid_edges[0] + grid_offset, grid_edges[1] + node_offset), dim=0
            )
        )

        xs.append(coords)
        hs.append(charges.unsqueeze(1))
        grid_coords.append(grids)
        densities.append(molecule["density_grids"].to(dtype=torch.float32))
        grid_weights.append(molecule["grid_weights"].to(dtype=torch.float32))
        full_grid_counts.append(
            float(molecule.get("full_grid_count", grids.shape[0]))
        )
        sample_counts.append(float(molecule.get("sample_count", grids.shape[0])))
        node_batches.append(torch.full((num_atoms,), graph_index, dtype=torch.long))
        grid_batches.append(
            torch.full((grids.shape[0],), graph_index, dtype=torch.long)
        )

        node_offset += num_atoms
        grid_offset += grids.shape[0]

    return {
        "x": torch.cat(xs, dim=0),
        "h": torch.cat(hs, dim=0),
        "grid_coords": torch.cat(grid_coords, dim=0),
        "density_grids": torch.cat(densities, dim=0),
        "grid_weights": torch.cat(grid_weights, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1),
        "grid_edge_index": torch.cat(grid_edge_indices, dim=1),
        "node_batch": torch.cat(node_batches, dim=0),
        "grid_batch": torch.cat(grid_batches, dim=0),
        "full_grid_counts": torch.tensor(full_grid_counts, dtype=torch.float32),
        "sample_counts": torch.tensor(sample_counts, dtype=torch.float32),
    }


def move_batch_to_device(batch, device):
    moved = {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    moved["grid_coords"] = moved["grid_coords"].detach().requires_grad_(True)
    return moved


def collate_graphs(batch, device):
    return move_batch_to_device(collate_graphs_cpu(batch), device)


def predict_density(model, batch, is_training):
    local_potential, gaussian_density = model(
        batch["h"],
        batch["x"],
        batch["edge_index"],
        batch["grid_coords"],
        batch["grid_edge_index"],
        batch["node_batch"],
        batch["grid_batch"],
    )
    if batch["grid_edge_index"].shape[1] == 0:
        # No atom-to-grid edges means the local potential has no coordinate
        # dependence, so its Laplacian is zero.  The Gaussian contribution
        # remains differentiable with respect to the model parameters.
        return gaussian_density

    first_derivatives = torch.autograd.grad(
        outputs=local_potential,
        inputs=batch["grid_coords"],
        grad_outputs=torch.ones_like(local_potential),
        create_graph=True,
        retain_graph=True,
    )[0]

    laplacian = torch.zeros_like(local_potential)
    for axis in range(3):
        second_derivatives = torch.autograd.grad(
            outputs=first_derivatives[:, axis],
            inputs=batch["grid_coords"],
            grad_outputs=torch.ones_like(first_derivatives[:, axis]),
            create_graph=is_training,
            retain_graph=is_training or axis < 2,
        )[0]
        laplacian = laplacian + second_derivatives[:, axis]
    local_density = laplacian / (-4.0 * torch.pi)
    return local_density + gaussian_density


def prepare_memory_data(
    dataset_dir,
    val_size=1000,
    test_size=0.1,
    random_state=42,
    batch_size=32,
    max_mol=None,
):
    from sklearn.model_selection import train_test_split

    all_molecules = load_all_molecules(dataset_dir, max_mol=max_mol)
    if not all_molecules:
        raise ValueError(f"No molecules loaded from {dataset_dir}")

    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)

    if len(all_molecules) < 3:
        train_molecules = all_molecules
        val_molecules = all_molecules
        test_molecules = all_molecules
    else:
        train_val, test_molecules = train_test_split(
            all_molecules,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
        )
        actual_val_size = min(val_size, len(train_val) - 1)
        val_molecules = random.sample(train_val, actual_val_size)
        val_ids = {molecule["dataset_id"] for molecule in val_molecules}
        train_molecules = [
            molecule for molecule in train_val if molecule["dataset_id"] not in val_ids
        ]

    print(f"Training molecules: {len(train_molecules)}")
    print(f"Validation molecules: {len(val_molecules)}")
    print(f"Test molecules: {len(test_molecules)}")

    data_split = {
        "train_ids": [molecule["dataset_id"] for molecule in train_molecules],
        "val_ids": [molecule["dataset_id"] for molecule in val_molecules],
        "test_ids": [molecule["dataset_id"] for molecule in test_molecules],
        "random_state": random_state,
        "val_size": val_size,
        "test_size": test_size,
    }

    num_workers = 0 if os.name == "nt" else 4
    train_dataset = MemoryDensityMatrixDataset(train_molecules, is_training=True)
    val_dataset = MemoryDensityMatrixDataset(val_molecules, is_training=False)
    test_dataset = MemoryDensityMatrixDataset(test_molecules, is_training=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_graphs_cpu,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader, data_split


def evaluate_with_batches(eval_loader, model, device, micro_batch_size=5000):
    model.eval()
    previous_requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    total_nmae = 0.0
    total_mae = 0.0
    total_mse = 0.0
    total_rmse = 0.0
    total_molecules = 0
    eps = 1e-12

    try:
        pbar = tqdm(eval_loader, desc="Evaluating", unit="mol")
        for molecules in pbar:
            if not molecules:
                continue
            molecule = molecules[0]
            num_grid = len(molecule["grid_coords"])
            weighted_abs_error = 0.0
            density_integral = 0.0
            integral_squared_error = 0.0

            for start in range(0, num_grid, micro_batch_size):
                end = min(start + micro_batch_size, num_grid)
                chunk = {
                    "charges": molecule["charges"],
                    "coords": molecule["coords"],
                    "grid_coords": molecule["grid_coords"][start:end],
                    "grid_weights": molecule["grid_weights"][start:end],
                    "density_grids": molecule["density_grids"][start:end],
                    "edge_index": molecule["edge_index"],
                }
                batch = collate_graphs([chunk], device)
                prediction = predict_density(model, batch, is_training=False)
                target = batch["density_grids"]
                weights = batch["grid_weights"]
                difference = target - prediction

                absolute_difference = torch.abs(difference)
                weights64 = weights.to(torch.float64)
                weighted_abs_error += torch.sum(
                    absolute_difference.to(torch.float64) * weights64
                ).item()
                density_integral += torch.sum(
                    torch.abs(target).to(torch.float64) * weights64
                ).item()
                integral_squared_error += torch.sum(
                    difference.to(torch.float64).square() * weights64
                ).item()

                del (
                    batch,
                    prediction,
                    target,
                    weights,
                    weights64,
                    difference,
                    absolute_difference,
                )

            mae = weighted_abs_error if weighted_abs_error >= 0.0 else float("nan")
            mse = (
                integral_squared_error
                if integral_squared_error >= 0.0
                else float("nan")
            )
            rmse = math.sqrt(mse) if math.isfinite(mse) else float("nan")
            nmae = (
                mae / density_integral
                if math.isfinite(mae) and density_integral > eps
                else float("nan")
            )
            total_nmae += nmae
            total_mae += mae
            total_mse += mse
            total_rmse += rmse
            total_molecules += 1
            pbar.set_postfix(
                nmae=f"{total_nmae / total_molecules:.6f}",
                mae=f"{total_mae / total_molecules:.6f}",
                mse=f"{total_mse / total_molecules:.6f}",
                rmse=f"{total_rmse / total_molecules:.6f}",
            )

        if total_molecules == 0:
            return float("inf"), float("inf"), float("inf"), float("inf"), 0
        return (
            total_nmae / total_molecules,
            total_mae / total_molecules,
            total_mse / total_molecules,
            total_rmse / total_molecules,
            total_molecules,
        )
    finally:
        for parameter, requires_grad in zip(model.parameters(), previous_requires_grad):
            parameter.requires_grad_(requires_grad)


def state_dict_to_cpu(state_dict):
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def save_checkpoint(
    save_dir,
    step,
    model,
    optimizer,
    scheduler,
    train_history,
    val_history,
    best_state,
    best_val_mae,
    best_step,
    channels_config,
    early_stopping_patience,
):
    checkpoint = {
        "step": step,
        "model_state_dict": state_dict_to_cpu(model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_history": train_history,
        "val_history": val_history,
        "best_model_state_dict": best_state,
        "best_val_mae": best_val_mae,
        "best_step": best_step,
        "channels_config": channels_config,
        "early_stopping_patience": early_stopping_patience,
    }
    torch.save(checkpoint, os.path.join(save_dir, f"checkpoint_step_{step}.pth"))


def restore_checkpoint(checkpoint_path, model, optimizer, scheduler):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    print(f"Resumed training from {checkpoint_path} at step {checkpoint['step']}")
    return (
        checkpoint["step"],
        checkpoint.get("train_history", []),
        checkpoint.get("val_history", []),
        checkpoint.get("best_model_state_dict"),
        checkpoint.get("best_val_mae", float("inf")),
        checkpoint.get("best_step", 0),
    )


def infinite_dataloader(dataloader):
    while True:
        yield from dataloader


def prefetch_first_training_batch(train_loader):
    train_iterator = infinite_dataloader(train_loader)
    print("Prefetching first training batch before model initialization...")
    first_batch = next(train_iterator)
    print("First training batch prefetched.")
    return train_iterator, first_batch


def train(
    max_steps=1_000_000,
    batch_size=32,
    learning_rate=1e-3,
    val_size=100,
    val_interval=1_000,
    checkpoint_interval=5_000,
    dataset_dir=str(Path(__file__).resolve().parents[2] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5"),
    max_mol=None,
    early_stopping_patience=EARLY_STOPPING_PATIENCE,
    erf_params_dir=None,
    checkpoint=None,
):
    save_dir = "training_results"
    os.makedirs(save_dir, exist_ok=True)

    train_loader, val_loader, test_loader, data_split = prepare_memory_data(
        dataset_dir,
        val_size=val_size,
        test_size=0.1,
        random_state=42,
        batch_size=batch_size,
        max_mol=max_mol,
    )
    with open(os.path.join(save_dir, "data_split.json"), "w", encoding="utf-8") as handle:
        json.dump(data_split, handle, ensure_ascii=False, indent=2)

    # Starting workers before CUDA initialization avoids PySCF/fork deadlocks.
    train_iterator, prefetched_batch = prefetch_first_training_batch(train_loader)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    channels_config = [(64, 128), (128, 128), (128, 64)]
    model = DeepHartree(
        channels_config,
        load_erf_parameters(erf_params_dir),
        r_cut=R_CUT_BOHR,
    ).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = PowerDecayScheduler(optimizer=optimizer)
    train_history = []
    val_history = []
    best_val_mae = float("inf")
    best_state = None
    best_step = 0
    step = 0

    if checkpoint is not None:
        (
            step,
            train_history,
            val_history,
            best_state,
            best_val_mae,
            best_step,
        ) = restore_checkpoint(checkpoint, model, optimizer, scheduler)
        if step > max_steps:
            raise ValueError(
                f"Checkpoint step {step} exceeds --max-steps {max_steps}"
            )

    pbar = tqdm(total=max_steps, desc="Training", initial=step)
    while step < max_steps:
        batch_cpu = prefetched_batch if prefetched_batch is not None else next(train_iterator)
        prefetched_batch = None
        batch = move_batch_to_device(batch_cpu, device)
        model.train()

        optimizer.zero_grad()
        prediction = predict_density(model, batch, is_training=True)
        loss, per_molecule_l1 = raw_grid_l1_loss(
            prediction,
            batch["density_grids"],
            batch["grid_weights"],
            batch["grid_batch"],
            batch["full_grid_counts"],
            batch["sample_counts"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        r2 = compute_r2_score_torch(batch["density_grids"], prediction).item()
        step += 1
        train_history.append(
            {
                "step": step,
                "train_loss": float(loss.item()),
                "train_molecule_l1_min": float(per_molecule_l1.min().item()),
                "train_molecule_l1_max": float(per_molecule_l1.max().item()),
            }
        )
        pbar.update(1)
        pbar.set_postfix(
            loss=f"{loss.item():.6f}",
            mol_min=f"{per_molecule_l1.min().item():.6f}",
            mol_max=f"{per_molecule_l1.max().item():.6f}",
            r2=f"{r2:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.3g}",
        )
        del batch, prediction, loss, per_molecule_l1

        stop_early = False
        if step % val_interval == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            val_nmae, val_mae, val_mse, val_rmse, num_molecules = evaluate_with_batches(
                val_loader, model, device
            )
            val_history.append(
                {
                    "step": step,
                    "val_nmae": float(val_nmae),
                    "val_mae": float(val_mae),
                    "val_mse": float(val_mse),
                    "val_rmse": float(val_rmse),
                    "num_molecules": int(num_molecules),
                }
            )
            validation_metrics_are_positive = all(
                math.isfinite(metric) and metric > 0.0
                for metric in (val_nmae, val_mae, val_rmse)
            )
            if (
                num_molecules > 0
                and validation_metrics_are_positive
                and val_mae < best_val_mae
            ):
                best_val_mae = val_mae
                best_step = step
                best_state = state_dict_to_cpu(model.state_dict())
                torch.save(best_state, os.path.join(save_dir, "best_model.pth"))
                print(f"New best validation L1 (MAE): {best_val_mae:.6f}")

            stop_early = step - best_step >= early_stopping_patience
            if stop_early:
                print(
                    f"Early stopping at step {step}: validation MAE did not improve "
                    f"for {step - best_step} steps."
                )

        if step % checkpoint_interval == 0 or stop_early:
            save_checkpoint(
                save_dir,
                step,
                model,
                optimizer,
                scheduler,
                train_history,
                val_history,
                best_state,
                best_val_mae,
                best_step,
                channels_config,
                early_stopping_patience,
            )
            print(f"Checkpoint saved at step {step}")
        if stop_early:
            break

    pbar.close()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored best model from step {best_step}")
        test_nmae, test_mae, test_mse, test_rmse, _ = evaluate_with_batches(
            test_loader, model, device
        )
        print(
            f"Test NMAE: {test_nmae:.6f}, MAE: {test_mae:.6f}, "
            f"MSE: {test_mse:.6f}, RMSE: {test_rmse:.6f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Train PaiNN on VQM24 PySCF density matrices")
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=1e-3)
    parser.add_argument("--val-size", "--val_size", dest="val_size", type=int, default=100)
    parser.add_argument("--val-interval", "--val_interval", dest="val_interval", type=int, default=1000)
    parser.add_argument(
        "--checkpoint-interval",
        "--checkpoint_interval",
        dest="checkpoint_interval",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--dataset-dir",
        "--dataset_dir",
        dest="dataset_dir",
        default=str(Path(__file__).resolve().parents[2] / "pyscf_dataset/vqm24_pbe_def2svp_dm_h5"),
    )
    parser.add_argument("--max-mol", type=int, default=None)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a full checkpoint_step_*.pth file to resume from",
    )
    parser.add_argument(
        "--erf-params-dir",
        default=None,
        help="Directory containing Gaussian parameter JSON files; defaults to the local core_density_fitting directory",
    )
    parser.add_argument(
        "--early-stopping-patience",
        "--early_stopping_patience",
        dest="early_stopping_patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="Stop after this many steps without validation MAE improvement",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_size=args.val_size,
        val_interval=args.val_interval,
        checkpoint_interval=args.checkpoint_interval,
        dataset_dir=args.dataset_dir,
        max_mol=args.max_mol,
        early_stopping_patience=args.early_stopping_patience,
        erf_params_dir=args.erf_params_dir,
        checkpoint=args.checkpoint,
    )
