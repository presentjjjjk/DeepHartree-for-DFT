import os
import sys
import glob
import numpy as np
import torch
from torch.utils.data import DataLoader
import random
import json
import importlib.util

# ==========================================
# Dynamically import local core logic from train.py (renamed to avoid conflicts)
# ==========================================
_local_train_path = os.path.join(os.path.dirname(__file__), "train.py")
_local_spec = importlib.util.spec_from_file_location("local_train_logic", _local_train_path)
_local_train = importlib.util.module_from_spec(_local_spec)
sys.modules["local_train_logic"] = _local_train
_local_spec.loader.exec_module(_local_train)

InMemoryDensityDataset = _local_train.InMemoryDensityDataset
collate_fn = _local_train.collate_fn
evaluate_with_batches = _local_train.evaluate_with_batches

# ==========================================
# Dynamically import existing network architecture and tools from painn library
# ==========================================
_painn_dir = r"../painn"
if _painn_dir not in sys.path:
    sys.path.insert(0, _painn_dir)

from painn import DeepHartree

_painn_train_path = os.path.join(_painn_dir, "train.py")
_spec = importlib.util.spec_from_file_location("painn_train_module", _painn_train_path)
_painn_train_mod = importlib.util.module_from_spec(_spec)
sys.modules["painn_train_module"] = _painn_train_mod
_spec.loader.exec_module(_painn_train_mod)
load_erf_parameters = _painn_train_mod.load_erf_parameters


def evaluate_zero_shot():
    dataset_dir = "data"
    save_path = "finetune_results/zero_shot_eval.json"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    npz_files = glob.glob(os.path.join(dataset_dir, "*.npz"))
    if len(npz_files) == 0:
        raise FileNotFoundError(f"Could not find any .npz files in {dataset_dir}. Please ensure data is generated.")
        
    print(f"Found {len(npz_files)} NPZ samples...")

    # Load all into memory and apply fixed dataset slice (absolutely identical seed to train.py)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    np.random.shuffle(npz_files)
    
    # Strictly extract the same last 15 conformations allocated for testing in train.py
    test_files = npz_files[85:]
    
    print(f"Loading into memory for zero-shot evaluation: (Test Set: {len(test_files)})...")
    test_dataset = InMemoryDensityDataset(test_files)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nEvaluation Device: {device}")

    input_channels = 32
    channels_config = [
        (input_channels, 40),
        (40, 48),
        (48, 48),
    ]

    param = load_erf_parameters()
    model = DeepHartree(channels_config, param).to(device)
    
    pretrained_path = "finetune_base_results/best_model.pth"#r"../energy_barrier/best_model.pth"
    if os.path.exists(pretrained_path):
        print(f"Loading original pretrained base weights (Zero-Shot from Base DeepHartree): {pretrained_path}")
        ckpt = torch.load(pretrained_path, map_location=device, weights_only=False)
        state = ckpt.get('model_state_dict', ckpt) 
        model.load_state_dict(state, strict=False)
    else:
        raise FileNotFoundError(f"Could not find the required original pretrained weights: {pretrained_path}")

    print("\n==================================")
    print("Starting Zero-Shot evaluation on test set with original weights...")
    print("==================================")
    
    # Reuse MAE evaluation loop consistent with original painn
    test_nmae, test_mae, test_rmse, _ = evaluate_with_batches(test_loader, model, None, device, input_channels)
    print(f"==> Original weights Test-Set Results (Weighted Metrics) | NMAE (Loss): {test_nmae:.6f}, MAE: {test_mae:.6f}, RMSE: {test_rmse:.6f}")
    
    # Save results struct for lateral comparison
    results = {
        "pretrained_weights_path": pretrained_path,
        "tested_samples": len(test_files),
        "test_weighted_nmae": float(test_nmae),
        "test_weighted_mae": float(test_mae),
        "test_weighted_rmse": float(test_rmse)
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"Original metrics results persistently saved to: {save_path}")
    print("Zero-Shot evaluation completed.")

if __name__ == '__main__':
    evaluate_zero_shot()
