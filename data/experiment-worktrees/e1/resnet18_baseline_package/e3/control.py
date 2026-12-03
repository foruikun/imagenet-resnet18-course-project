import hashlib
import json
import math
from pathlib import Path

from baseline.utils import ROOT, digest
from e4.control import reference_b0, validate_control as validate_dropout_control
from e4.control import source_fingerprint as dropout_fingerprint

STRENGTHS = {'E3': .1, 'E3_A0': 0., 'E3_A05': .05}


def check_recipe(cfg):
    reference = reference_b0()['metadata']['recipe']
    if set(cfg) != set(reference) | {'label_smoothing'}:
        raise ValueError('E3 requires all B0 fields plus label_smoothing')
    value = cfg['label_smoothing']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('label_smoothing must be finite')
    if cfg['experiment_id'] not in STRENGTHS or value != STRENGTHS[cfg['experiment_id']]:
        raise ValueError('E3=.1, E3_A0=0, E3_A05=.05 are the predefined configurations')
    changed = [key for key in reference if key not in {'owner', 'experiment_id'} and cfg[key] != reference[key]]
    if changed:
        raise ValueError(f'B0 control settings changed: {changed}')
    return cfg


def load_recipe(path=ROOT / 'config_e3.json'):
    return check_recipe(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def validate_control(recipe, data, env):
    check_recipe(recipe)
    proxy = {key: value for key, value in recipe.items() if key != 'label_smoothing'}
    proxy.update(experiment_id='E4_A0', dropout_p=0.)
    control = validate_dropout_control(proxy, data, env)
    control.pop('dropout_p')
    control.update(modification='training CrossEntropyLoss label smoothing only',
                   label_smoothing=recipe['label_smoothing'])
    return control


def source_fingerprint():
    hashes = dropout_fingerprint()['files']
    paths = list((ROOT / 'e3').glob('*.py')) + [ROOT / 'run_e3.py']
    for path in paths:
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return dict(sha256=digest(hashes), files=hashes, normalization='CRLF converted to LF')
