import json
import shutil
from pathlib import Path

from baseline.utils import ROOT, write_json
from e3.control import reference_b0, validate_control


def compare_and_export(run_dir):
    run_dir = Path(run_dir)
    result = json.loads((run_dir / 'result.json').read_text(encoding='utf-8'))
    independent = json.loads((run_dir / 'independent_eval.json').read_text(encoding='utf-8'))
    meta = result['metadata']
    if result['status'] != 'complete' or not result['formal'] or result['epoch'] != 90:
        raise ValueError('E3 formal training must finish its 90-epoch budget')
    control = validate_control(meta['recipe'], meta['data'], meta['environment'])
    if not independent['formal'] or independent['training_git'] != meta['git'] or independent['recipe'] != meta['recipe']:
        raise ValueError('Independent evaluation provenance differs')
    if independent['data_sha256'] != meta['data']['validation_sha256']:
        raise ValueError('Independent validation inventory differs')
    if independent['evaluated_images'] != 50000 or any(independent[k] != result[k] for k in ('top1', 'top5')):
        raise ValueError('Independent evaluation metrics differ')
    destination = ROOT.parent / 'records' / meta['recipe']['experiment_id']
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('result.json', 'metadata.json', 'effective_recipe.json', 'experiment_record.csv',
                 'history.csv', 'curves.png', 'independent_eval.json', 'console.log'):
        shutil.copy2(run_dir / name, destination / name)
    b0 = reference_b0()
    summary = dict(experiment=meta['recipe']['experiment_id'], label_smoothing=meta['recipe']['label_smoothing'],
                   owner=meta['recipe']['owner'], operator=meta['operator'], control=control,
                   top1=result['top1'], top5=result['top5'], baseline_top1=b0['top1'], baseline_top5=b0['top5'],
                   delta_top1_pp=result['top1']-b0['top1'], delta_top5_pp=result['top5']-b0['top5'],
                   independent_evaluation_matches=True, human_cross_review='pending',
                   training_manifest=str(run_dir / 'train_manifest.json'),
                   selected_sha256=meta['data']['selected_sha256'])
    write_json(destination / 'comparison.json', summary)
    return summary
