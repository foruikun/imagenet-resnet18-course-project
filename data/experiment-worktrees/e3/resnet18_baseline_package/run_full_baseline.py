"""Run preflight, two-epoch timing, the remaining budget and independent evaluation."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
BASELINE = RUNS / 'baseline'
STATUS = RUNS / 'pipeline_status.json'


def status(stage, **details):
    payload = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **details)
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(STATUS)
    print(stage, flush=True)


def command(*arguments):
    status('running', command=list(arguments))
    subprocess.run([sys.executable, '-u', str(ROOT / 'run_baseline.py'), *arguments],
                   cwd=ROOT, check=True)


def main():
    RUNS.mkdir(exist_ok=True)
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    if not shutil.which('git'):
        git_folder = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Git' / 'cmd'
        os.environ['PATH'] = str(git_folder) + os.pathsep + os.environ.get('PATH', '')
    if os.name == 'nt':
        # Keep the computer awake for this process's training work.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        command('doctor')
        command('check')
        command('smoke')
        command('real-smoke')
        if not (BASELINE / 'last.pt').exists():
            command('train', '--stop-after', '2')
        result = json.loads((BASELINE / 'result.json').read_text(encoding='utf-8'))
        history = (BASELINE / 'history.csv').read_text(encoding='utf-8-sig')
        print('Two-epoch timing and metrics:\n' + history, flush=True)
        if result['status'] != 'complete':
            command('resume')
        result = json.loads((BASELINE / 'result.json').read_text(encoding='utf-8'))
        if result['status'] != 'complete' or result['formal'] is not True:
            raise ValueError('Training did not complete its formal budget')
        command('eval')
        independent = json.loads((BASELINE / 'independent_eval.json').read_text(encoding='utf-8'))
        for key in ('top1', 'top5', 'evaluated_images'):
            if independent[key] != result[key]:
                raise ValueError(f'Independent evaluation differs for {key}')
        records = ROOT.parent / 'records' / 'B0'
        records.mkdir(parents=True, exist_ok=True)
        for name in ('result.json', 'metadata.json', 'effective_recipe.json',
                     'experiment_record.csv', 'history.csv', 'curves.png', 'independent_eval.json'):
            shutil.copy2(BASELINE / name, records / name)
        shutil.copy2(ROOT / 'config_baseline.json', records / 'config_baseline.json')
        report = ROOT.parent / 'data' / 'imagenet-imagefolder' / 'conversion_report.json'
        shutil.copy2(report, records / 'conversion_report.json')
        subprocess.run(['git', 'add', '--', 'records/B0'], cwd=ROOT.parent, check=True)
        subprocess.run(['git', 'commit', '-m', 'Record B0 training and independent validation results'],
                       cwd=ROOT.parent, check=True)
        status('complete', top1=result['top1'], top5=result['top5'],
               evaluated_images=independent['evaluated_images'], records=str(records))
    except BaseException as error:
        status('failed', error_type=type(error).__name__, message=str(error))
        raise
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
