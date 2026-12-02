"""Freeze the E1 recipes against the recorded B0 experiment."""
import hashlib
import json
from pathlib import Path

from baseline.utils import ROOT, digest
from e4.control import source_fingerprint as shared_fingerprint
from e4.control import validate_control as validate_b0

STRENGTHS = {
    'E1': (.2, .2, .2, 0),
    'E1_A0': (0, 0, 0, 0),
    'E1_AS0': (.2, .2, 0, 0),
}
PARAMETERS = ('brightness', 'contrast', 'saturation', 'hue')
RECORD = ROOT.parent / 'records' / 'B0' / 'result.json'


def reference_b0():
    return json.loads(RECORD.read_text(encoding='utf-8-sig'))


def check_recipe(cfg):
    b0 = reference_b0()['metadata']['recipe']
    if set(cfg) != set(b0) | {'color_jitter'}:
        raise ValueError('E1 requires all B0 fields plus color_jitter.')
    changed = [key for key in b0 if key not in ('owner', 'experiment_id')
               and (type(cfg[key]) is not type(b0[key]) or cfg[key] != b0[key])]
    if changed:
        raise ValueError(f'B0 control settings changed: {changed}')
    strengths = STRENGTHS.get(cfg['experiment_id'])
    jitter = cfg['color_jitter']
    if (strengths is None or not isinstance(jitter, dict) or set(jitter) != set(PARAMETERS)
            or any(type(jitter[key]) not in (float, int) or jitter[key] != value
                   for key, value in zip(PARAMETERS, strengths))):
        raise ValueError('Use one of the fixed E1 ColorJitter configurations (hue=0).')
    return cfg


def load_recipe(path=ROOT / 'config_e1.json'):
    return check_recipe(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def validate_control(recipe, data, env):
    check_recipe(recipe)
    # E3 uses the same frozen B0 inventory, software, GPU and source checks.
    proxy = {key: value for key, value in recipe.items() if key != 'color_jitter'}
    proxy.update(experiment_id='E4_A0', dropout_p=0.)
    control = validate_b0(proxy, data, env)
    control.pop('dropout_p')
    control.update(modification='training ColorJitter only', color_jitter=recipe['color_jitter'])
    return control


def source_fingerprint():
    hashes = shared_fingerprint()['files']
    paths = list((ROOT / 'e1').glob('*.py')) + [ROOT / 'run_e1.py', RECORD]
    for path in paths:
        name = path.relative_to(ROOT.parent).as_posix()
        hashes[name] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return dict(sha256=digest(hashes), files=hashes, normalization='CRLF converted to LF')
