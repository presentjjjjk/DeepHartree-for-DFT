# this file is used to read the model
from painn import DeepHartree
from utils import load_erf_parameters
import torch

def load_best_model(best_model_path, device):
    channels_config = [
        (32, 40),
        (40, 48),
        (48, 48),
    ]

    # channels_config = [
    #     (64, 128),
    #     (128, 128),
    #     (128, 64),
    # ]
    param = load_erf_parameters()
    model = DeepHartree(channels_config,param).to(device)
    ckpt = torch.load(best_model_path, map_location=device)
    # Compatibility: if file is a checkpoint (contains 'model_state_dict'), unwrap; otherwise use as state_dict directly
    state_dict = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model
