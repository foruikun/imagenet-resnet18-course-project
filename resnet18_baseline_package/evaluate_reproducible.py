"""Evaluate an existing experiment with the numerical settings used during training."""
import os
import runpy
import sys
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('e1', 'e2', 'e3', 'e4'):
        raise SystemExit('Usage: evaluate_reproducible.py e3 [entry-point options]')
    entry = Path(__file__).resolve().parent / f'run_{sys.argv[1]}.py'
    sys.argv = [str(entry), 'eval', *sys.argv[2:]]
    runpy.run_path(str(entry), run_name='__main__')
