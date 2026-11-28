
import json
from pathlib import Path
import torch


def load_config(config_path):
    """Load an experiment configuration from a JSON file."""
    with open(config_path, "r") as file:
        return json.load(file)


def get_device():
    """Select CUDA when available; otherwise use CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def load_checkpoint(model, checkpoint_path, device=None):
    """
    Load model parameters from a training checkpoint.

    Returns the checkpoint dictionary after loading its model state.
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    state_dict = checkpoint.get(
        "model_state_dict", checkpoint
    )

    model.load_state_dict(state_dict)
    model.to(device)

    return checkpoint
