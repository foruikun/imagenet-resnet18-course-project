"""Add torchvision RandomErasing to the training pipeline after ToTensor and Normalize."""
from torchvision import transforms as T

from baseline.data import build_data as build_b0_data
from .control import check_random_erasing


def attach_random_erasing(transform, params):
    """Attach RandomErasing strictly after ToTensor and Normalize when p > 0.

    When p == 0, do not append RandomErasing at all: torchvision.transforms.RandomErasing
    still invokes torch.rand(1) even for p=0, which would shift the PyTorch RNG stream
    relative to B0.
    """
    check_random_erasing(params)
    ops = transform.transforms
    if len(ops) < 2 or not isinstance(ops[-2], T.ToTensor) or not isinstance(ops[-1], T.Normalize):
        raise ValueError(
            'Expected B0 training transform to end with [ToTensor, Normalize] before appending RandomErasing.'
        )
    if float(params['p']) > 0.0:
        ops.append(
            T.RandomErasing(
                p=float(params['p']),
                scale=(float(params['scale'][0]), float(params['scale'][1])),
                ratio=(float(params['ratio'][0]), float(params['ratio'][1])),
                value=params['value'],
                inplace=False,
            )
        )
    return transform


def build_data(root, recipe, formal=True):
    training, validation, metadata, selected = build_b0_data(root, recipe, formal)
    attach_random_erasing(training.dataset.transform, recipe['random_erasing'])
    return training, validation, metadata, selected


def transform_names(transform):
    return [type(op).__name__ for op in transform.transforms]
