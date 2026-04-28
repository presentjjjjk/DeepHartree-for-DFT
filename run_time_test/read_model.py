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
    param = load_erf_parameters()
    model = DeepHartree(channels_config,param).to(device)
    state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model