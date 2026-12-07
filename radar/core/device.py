"""Where CNNs train (D15): $RADAR_DEVICE if set, else CUDA when available, else CPU."""
import os

import torch


def device() -> torch.device:
    name = os.environ.get("RADAR_DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
