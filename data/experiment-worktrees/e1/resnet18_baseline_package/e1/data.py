"""Add color augmentation to the selected training dataset only."""
from torchvision.transforms import ColorJitter

from baseline.data import build_data as build_b0_data


def build_data(root, recipe, formal=True):
    training, validation, metadata, selected = build_b0_data(root, recipe, formal)
    params = recipe['color_jitter']
    # Even an all-zero ColorJitter draws a random permutation. Skip the call entirely.
    if any(params.values()):
        operations = training.dataset.transform.transforms
        # Keep B0 crop/flip first and tensor conversion/normalization last.
        operations.insert(-2, ColorJitter(**params))
    return training, validation, metadata, selected
