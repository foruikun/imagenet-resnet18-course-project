import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def load_recipe(path=ROOT / 'config_baseline.json'):
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    expected = {'experiment_id', 'owner', 'seed', 'subset_seed', 'train_per_class', 'image_size',
                'resize_size', 'interpolation', 'batch_size', 'workers', 'epochs', 'lr',
                'momentum', 'weight_decay', 'lr_step', 'lr_gamma', 'amp', 'log_every'}
    if set(cfg) != expected:
        raise ValueError('配置字段不完整或包含未知字段，请参照 config_baseline.json。')
    for name in ['seed', 'subset_seed', 'train_per_class', 'workers']:
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f'{name} 必须是非负整数。')
    for name in ['image_size', 'resize_size', 'batch_size', 'epochs', 'lr_step', 'log_every']:
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f'{name} 必须是正整数。')
    if cfg['image_size'] < 32 or cfg['resize_size'] < cfg['image_size']:
        raise ValueError('image_size至少32，resize_size不得小于image_size。')
    for name in ['lr', 'momentum', 'weight_decay', 'lr_gamma']:
        if not isinstance(cfg[name], (int, float)) or not math.isfinite(cfg[name]):
            raise ValueError(f'{name} 必须是有限数值。')
    if cfg['lr'] <= 0 or not 0 <= cfg['momentum'] < 1 or cfg['weight_decay'] < 0 or not 0 < cfg['lr_gamma'] <= 1:
        raise ValueError('学习率、momentum、weight_decay或衰减系数不合法。')
    if cfg['interpolation'] != 'bicubic' or type(cfg['amp']) is not bool:
        raise ValueError('本baseline固定bicubic插值；amp必须为true/false。')
    return cfg


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def source_fingerprint():
    paths = list((ROOT / 'baseline').glob('*.py')) + [ROOT / 'run_baseline.py', ROOT / 'model_config.json',
              ROOT / 'source_preprocessor_config.json', ROOT / 'requirements.txt']
    hashes = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(paths)}
    return dict(sha256=digest(hashes), files=hashes)


def git_version(required=False):
    try:
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain',
                                              '--untracked-files=all'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, True
    if required and (not commit or dirty):
        raise ValueError('正式实验需要已提交且干净的Git仓库。请将包内文件放入课程仓库，git add并commit后再训练；详见先看这里.md。')
    return dict(commit=commit, dirty=dirty)


def environment():
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = dict(name=props.name, memory_gib=round(props.total_memory/2**30, 2))
    return dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                torchvision=torchvision.__version__, transformers=transformers.__version__,
                cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(), gpu=gpu)


def select_device(allow_cpu=False):
    if torch.cuda.is_available():
        return torch.device('cuda')
    if not allow_cpu:
        raise ValueError('没有检测到可用CUDA。4070 Ti请安装GPU版PyTorch并检查驱动；本包提供环境检查。CPU正式训练需显式加--allow-cpu，通常耗时很长。')
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    return torch.device('cpu')
