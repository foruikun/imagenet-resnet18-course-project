"""Freeze E2 RandomErasing recipes and validate single-factor control against B0."""
import hashlib
import json
import math
from pathlib import Path

from baseline.utils import ROOT, digest
from e4.control import source_fingerprint as shared_fingerprint
from e4.control import validate_control as validate_b0

RECORD = ROOT.parent / 'records' / 'B0' / 'result.json'
ERASING_KEYS = ('p', 'scale', 'ratio', 'value')
STRENGTHS = {
    'E2': {'p': 0.5, 'scale': [0.02, 0.33], 'ratio': [0.3, 3.3], 'value': 0.0},
    'E2_A0': {'p': 0.0, 'scale': [0.02, 0.33], 'ratio': [0.3, 3.3], 'value': 0.0},
    'E2_A25': {'p': 0.25, 'scale': [0.02, 0.33], 'ratio': [0.3, 3.3], 'value': 0.0},
}


def reference_b0():
    return json.loads(RECORD.read_text(encoding='utf-8-sig'))


def _is_finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _check_pair(pair, name, low_exclusive=True, upper_bound=None):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f'random_erasing.{name} must be a 2-element list/tuple.')
    low, high = pair
    if not (_is_finite_number(low) and _is_finite_number(high)):
        raise ValueError(f'random_erasing.{name} elements must be finite numbers.')
    if low_exclusive and low <= 0:
        raise ValueError(f'random_erasing.{name}[0] must be > 0.')
    if not low_exclusive and low < 0:
        raise ValueError(f'random_erasing.{name}[0] must be >= 0.')
    if low > high:
        raise ValueError(f'random_erasing.{name}[0] must be <= {name}[1].')
    if upper_bound is not None and high > upper_bound:
        raise ValueError(f'random_erasing.{name}[1] must be <= {upper_bound}.')


def check_random_erasing(params):
    if not isinstance(params, dict) or set(params) != set(ERASING_KEYS):
        raise ValueError(f'random_erasing must contain exactly keys {ERASING_KEYS}.')
    p = params['p']
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError('random_erasing.p must be a finite number in [0, 1].')
    _check_pair(params['scale'], 'scale', low_exclusive=True, upper_bound=1.0)
    _check_pair(params['ratio'], 'ratio', low_exclusive=True)
    value = params['value']
    if isinstance(value, str):
        if value != 'random':
            raise ValueError('random_erasing.value string must be "random".')
    elif isinstance(value, (list, tuple)):
        if len(value) != 3 or not all(_is_finite_number(v) for v in value):
            raise ValueError('random_erasing.value sequence must have 3 finite numbers.')
    elif not _is_finite_number(value):
        raise ValueError('random_erasing.value must be a finite number, 3-number sequence, or "random".')
    return params


def check_recipe(cfg):
    b0 = reference_b0()['metadata']['recipe']
    if set(cfg) != set(b0) | {'random_erasing'}:
        raise ValueError('E2 requires all B0 fields plus random_erasing.')
    changed = [key for key in b0 if key not in ('owner', 'experiment_id')
               and (type(cfg[key]) is not type(b0[key]) or cfg[key] != b0[key])]
    if changed:
        raise ValueError(f'B0 control settings changed: {changed}')
    params = check_random_erasing(cfg['random_erasing'])
    exp_id = cfg['experiment_id']
    if exp_id not in STRENGTHS:
        raise ValueError(f'Predefined E2 experiment_id must be one of {tuple(STRENGTHS)}.')
    expected = STRENGTHS[exp_id]
    if (float(params['p']) != float(expected['p'])
            or [float(v) for v in params['scale']] != expected['scale']
            or [float(v) for v in params['ratio']] != expected['ratio']
            or params['value'] != expected['value']
            or isinstance(params['value'], bool)):
        raise ValueError(f'{exp_id} requires predefined frozen random_erasing={expected}.')
    return cfg


def load_recipe(path=ROOT / 'config_e2.json'):
    return check_recipe(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def validate_control(recipe, data, env):
    check_recipe(recipe)
    proxy = {key: value for key, value in recipe.items() if key != 'random_erasing'}
    proxy.update(experiment_id='E4_A0', dropout_p=0.0)
    control = validate_b0(proxy, data, env)
    control.pop('dropout_p', None)
    b0 = reference_b0()
    control.update(
        baseline_record='records/B0/result.json',
        baseline_top1=b0['top1'],
        baseline_top5=b0['top5'],
        modification='training torchvision RandomErasing after ToTensor and Normalize only',
        transform_order='RandomResizedCrop -> RandomHorizontalFlip -> ToTensor -> Normalize -> RandomErasing',
        fill_value_meaning='0.0 in normalized space equals ImageNet per-channel RGB mean [0.485, 0.456, 0.406]',
        random_erasing=recipe['random_erasing'],
        zero_p_skips_transform=True,
    )
    return control


def source_fingerprint():
    hashes = dict(shared_fingerprint()['files'])
    paths = sorted((ROOT / 'e2').glob('*.py')) + [ROOT / 'run_e2.py', RECORD]
    for path in paths:
        key = path.relative_to(ROOT.parent).as_posix() if path == RECORD else path.relative_to(ROOT).as_posix()
        hashes[key] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return dict(sha256=digest(hashes), files=hashes, normalization='CRLF converted to LF')
