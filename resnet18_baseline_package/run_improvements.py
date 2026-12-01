"""Sequential E3 and E4 training, independent evaluation and record export."""
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
STATUS = RUNS / 'improvements_status.json'


def status(stage, experiment, **details):
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(stage=stage, experiment=experiment,
        utc=datetime.now(timezone.utc).isoformat(), **details), indent=2), encoding='utf-8')
    temporary.replace(STATUS)


def command(experiment, action):
    status('running', experiment, action=action)
    print(f'\n=== {experiment} {action} ===', flush=True)
    with (RUNS / 'improvements.log').open('a', encoding='utf-8') as log:
        log.write(f'\n=== {experiment} {action} ===\n')
        with subprocess.Popen([sys.executable, '-u', str(ROOT / f'run_{experiment.lower()}.py'), action],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding='utf-8', errors='replace', bufsize=1) as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if child.wait():
                raise RuntimeError(f'{experiment} {action} failed with exit code {child.returncode}')


def main():
    RUNS.mkdir(exist_ok=True)
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PATH'] = 'C:/Program Files/Git/cmd' + os.pathsep + os.environ.get('PATH', '')
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    started = time.monotonic()
    experiment = 'E3'
    try:
        for experiment in ('E3', 'E4'):
            command(experiment, 'check')
            command(experiment, 'real-smoke')
            out = RUNS / experiment
            result_path = out / 'result.json'
            result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {}
            if result.get('status') != 'complete':
                command(experiment, 'resume' if (out / 'last.pt').exists() else 'train')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            if result.get('status') != 'complete' or not result.get('formal') or result.get('epoch') != 90:
                raise ValueError(f'{experiment} did not complete its formal training budget')
            command(experiment, 'eval')
            checked = json.loads((out / 'independent_eval.json').read_text(encoding='utf-8'))
            if checked['evaluated_images'] != 50000 or any(checked[k] != result[k] for k in ('top1', 'top5')):
                raise ValueError(f'{experiment} independent evaluation differs')
            command(experiment, 'compare')
            destination = f'records/{experiment}'
            subprocess.run(['git', 'add', '--', destination], cwd=ROOT.parent, check=True)
            changed = subprocess.run(['git', 'diff', '--cached', '--quiet', '--', destination], cwd=ROOT.parent)
            if changed.returncode == 1:
                subprocess.run(['git', 'commit', '-m', f'Record {experiment} training and independent evaluation',
                                '--', destination], cwd=ROOT.parent, check=True)
            elif changed.returncode:
                raise RuntimeError('Could not inspect staged experiment records')
        status('complete', 'E3+E4', elapsed_seconds=time.monotonic()-started)
    except BaseException as error:
        status('failed', experiment, error_type=type(error).__name__, message=str(error))
        raise
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    main()
