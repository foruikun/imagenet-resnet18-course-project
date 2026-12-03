import hashlib
import json
import math
from pathlib import Path

from baseline.utils import ROOT, digest

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'reference_b0.json'
IGNORED_RECIPE_FIELDS = {'experiment_id', 'owner', 'dropout_p'}


def reference_b0():
    return json.loads(REFERENCE.read_text(encoding='utf-8'))


def load_recipe(path=ROOT / 'config_e4.json'):
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    reference = reference_b0()['metadata']['recipe']
    if set(cfg) != set(reference) | {'dropout_p'}:
        raise ValueError('E4配置必须包含B0全部字段及dropout_p。')
    p = cfg['dropout_p']
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError('dropout_p必须在[0,1)内。')
    if cfg['experiment_id'] not in {'E4', 'E4_A0'}:
        raise ValueError('实验编号应为E4或E4_A0。')
    expected_p = .2 if cfg['experiment_id'] == 'E4' else 0.
    if p != expected_p:
        raise ValueError(f'{cfg["experiment_id"]}预先固定dropout_p={expected_p}，不依据验证集搜索强度。')
    differences = [k for k in reference if k not in IGNORED_RECIPE_FIELDS and cfg[k] != reference[k]]
    if differences:
        raise ValueError(f'单因素对照要求保持B0配方，以下字段改变：{differences}')
    return cfg


def verify_b0_source():
    reference = reference_b0()
    normalized = []
    for name, expected in reference['metadata']['source']['files'].items():
        content = (ROOT / name).read_bytes()
        raw = hashlib.sha256(content).hexdigest()
        lf = hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest()
        if raw != expected:
            if lf != expected:
                raise ValueError(f'B0源码不匹配：{name}。本实验只允许增加分类头Dropout，不改变基线实现。')
            normalized.append(name)
    return dict(verified=True, reference_commit=reference['metadata']['git']['commit'],
                reference_sha256=reference['metadata']['source']['sha256'],
                matching_policy='exact bytes or CRLF-to-LF only', normalized_line_endings=normalized)


def source_fingerprint():
    paths = list((ROOT / 'baseline').glob('*.py')) + list(HERE.glob('*.py'))
    paths += [ROOT / 'run_baseline.py', ROOT / 'run_e4.py', ROOT / 'model_config.json',
              ROOT / 'source_preprocessor_config.json', ROOT / 'requirements.txt', REFERENCE]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for p in sorted(paths)}
    return dict(sha256=digest(hashes), files=hashes, normalization='CRLF converted to LF; no other edits')


def validate_control(recipe, data, env):
    reference = reference_b0()
    if reference['status'] != 'complete' or not reference['formal']:
        raise ValueError('冻结B0记录不是已完成的正式实验。')
    old = reference['metadata']
    changes = [key for key, value in old['recipe'].items()
               if key not in IGNORED_RECIPE_FIELDS and recipe.get(key) != value]
    if changes:
        raise ValueError(f'与B0配方不一致：{changes}')
    expected_p = {'E4': .2, 'E4_A0': 0.}.get(recipe.get('experiment_id'))
    if expected_p is None or recipe.get('dropout_p') != expected_p:
        raise ValueError('实验编号和预先固定的Dropout强度不匹配。')
    for key in ['n_train', 'n_val', 'num_classes', 'selected_sha256', 'validation_sha256', 'subset_seed', 'train_per_class']:
        if data.get(key) != old['data'][key]:
            raise ValueError(f'与B0数据不一致：{key}。请使用同一训练子集和完整验证集。')
    for key in ['torch', 'torchvision', 'transformers', 'cuda_build']:
        if env.get(key) != old['environment'][key]:
            raise ValueError(f'与B0软件环境不一致：{key}。应沿用B0训练环境。')
    gpu = env.get('gpu') or {}
    expected_gpu = old['environment'].get('gpu') or {}
    if gpu.get('name') != expected_gpu.get('name'):
        raise ValueError('本次受控实验固定使用B0的RTX 4070 Ti电脑，请在原训练电脑执行。')
    return dict(verified=True, recipe_matched=True, selected_training_matched=True,
                validation_matched=True, framework_matched=True, gpu_matched=True,
                baseline_source=verify_b0_source(), baseline_record=reference['record_url'],
                baseline_top1=reference['top1'], baseline_top5=reference['top5'],
                modification='Dropout after flatten, before linear; disabled during eval',
                dropout_p=recipe['dropout_p'])
