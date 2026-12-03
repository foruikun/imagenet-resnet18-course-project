"""Export the final full-validation comparison and its reproducibility records."""
import json
import shutil
from pathlib import Path

from baseline.utils import ROOT, write_json
from .control import reference_b0, validate_control


def export(run_dir, recipe, destination=None):
    run_dir = Path(run_dir)
    result = json.loads((run_dir / 'result.json').read_text(encoding='utf-8'))
    independent = json.loads((run_dir / 'independent_eval.json').read_text(encoding='utf-8'))
    meta = result['metadata']
    if (result['status'] != 'complete' or not result['formal']
            or result['epoch'] != recipe['epochs'] or meta['recipe'] != recipe
            or result['evaluated_images'] != 50000):
        raise ValueError('Export requires a completed formal run for this config.')
    control = validate_control(recipe, meta['data'], meta['environment'])
    if (not independent['formal'] or independent['epoch'] != result['epoch']
            or independent['training_git'] != meta['git'] or independent['recipe'] != recipe
            or independent['data_sha256'] != meta['data']['validation_sha256']
            or independent['checkpoint_rule'] != 'last_epoch'
            or independent['evaluated_images'] != 50000
            or any(independent[key] != result[key] for key in ('top1', 'top5'))):
        raise ValueError('Independent evaluation must match the final epoch, inventory and metrics.')
    destination = Path(destination) if destination else ROOT.parent / 'records' / recipe['experiment_id']
    names = ('result.json', 'metadata.json', 'effective_recipe.json', 'experiment_record.csv',
             'history.csv', 'curves.png', 'independent_eval.json')
    for name in names:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)
    destination.mkdir(parents=True, exist_ok=False)
    for name in names:
        shutil.copy2(run_dir / name, destination / name)
    b0 = reference_b0()
    summary = dict(experiment=recipe['experiment_id'], color_jitter=recipe['color_jitter'],
                   operator=meta['operator'], control=control, commit=meta['git']['commit'],
                   epoch=result['epoch'], evaluated_images=50000,
                   top1=result['top1'], top5=result['top5'],
                   baseline_top1=b0['top1'], baseline_top5=b0['top5'],
                   delta_top1_pp=round(result['top1']-b0['top1'], 3),
                   delta_top5_pp=round(result['top5']-b0['top5'], 3),
                   selected_sha256=meta['data']['selected_sha256'],
                   independent_evaluation_matches=True, human_cross_review='pending')
    write_json(destination / 'comparison.json', summary)
    return destination, summary
