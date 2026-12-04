"""Compare actual, completed E4 records against the frozen real B0."""
import csv
import json
import shutil
from pathlib import Path

from baseline.utils import write_json
from .control import reference_b0, validate_control


def compare_and_export(run_dir, destination):
    run_dir, destination = Path(run_dir), Path(destination)
    result = json.loads((run_dir / 'result.json').read_text(encoding='utf-8'))
    if result.get('status') != 'complete' or result.get('formal') is not True:
        raise ValueError('只能比较已完成的正式E4/E4_A0结果；人工测试和未完成训练不能导出成课程结果。')
    meta = result['metadata']; recipe = meta['recipe']
    control = validate_control(recipe, meta['data'], meta['environment'])
    if result['epoch'] != 90 or result['evaluated_images'] != 50000 or not meta['control']['verified']:
        raise ValueError('训练预算或评估样本数不满足本次冻结的B0对照。')
    if meta['checkpoint_rule'] != 'last_epoch' or not meta['git'].get('commit') or meta['git']['dirty']:
        raise ValueError('需要最后一轮、干净Git版本和真实commit记录。')
    b0 = reference_b0()
    independent = run_dir / 'independent_eval.json'
    independently_checked = False
    if independent.exists():
        checked = json.loads(independent.read_text(encoding='utf-8'))
        if not checked.get('formal') or checked['evaluated_images'] != 50000 or checked['recipe'] != recipe:
            raise ValueError('独立评估与E4配置/验证规模不一致。')
        if checked.get('data_sha256') != meta['data']['validation_sha256']:
            raise ValueError('独立评估的验证集摘要不一致。')
        if checked.get('training_git') != meta['git']:
            raise ValueError('独立评估的训练版本与结果不一致。')
        if any(abs(checked[k]-result[k]) > 1e-9 for k in ['top1', 'top5']):
            raise ValueError('独立评估Top-k与训练末尾不一致，先排查，不自动导出成功结论。')
        independently_checked = True
    summary = dict(experiment=recipe['experiment_id'], owner=recipe['owner'], dropout_p=recipe['dropout_p'],
                   baseline_top1=b0['top1'], baseline_top5=b0['top5'],
                   experiment_top1=result['top1'], experiment_top5=result['top5'],
                   delta_top1_percentage_points=result['top1']-b0['top1'],
                   delta_top5_percentage_points=result['top5']-b0['top5'],
                   baseline_hours=b0['elapsed_seconds']/3600, experiment_hours=result['elapsed_seconds']/3600,
                   baseline_seed=b0['metadata']['recipe']['seed'], experiment_seed=recipe['seed'],
                   control=control, independent_evaluation_present=independently_checked,
                   reviewer=meta.get('reviewer', '待实际复核者另行填写'),
                   interpretation='Single-seed descriptive comparison; no claim of stable improvement or causality.')
    destination.mkdir(parents=True, exist_ok=True)
    # Copy real source artifacts. Never copy a B0 result and relabel it as E4.
    for name in ['result.json', 'metadata.json', 'effective_recipe.json', 'experiment_record.csv',
                 'history.csv', 'curves.png', 'console.log', 'independent_eval.json']:
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, destination / name)
    write_json(destination / 'comparison.json', summary)
    with (destination / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['experiment', 'dropout_p', 'top1', 'top5', 'delta_top1_pp', 'delta_top5_pp', 'hours']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerow(dict(experiment='B0', dropout_p=0., top1=b0['top1'], top5=b0['top5'],
                             delta_top1_pp=0., delta_top5_pp=0., hours=b0['elapsed_seconds']/3600))
        writer.writerow(dict(experiment=recipe['experiment_id'], dropout_p=recipe['dropout_p'],
                             top1=result['top1'], top5=result['top5'],
                             delta_top1_pp=summary['delta_top1_percentage_points'],
                             delta_top5_pp=summary['delta_top5_percentage_points'], hours=result['elapsed_seconds']/3600))
    write_json(destination / 'train_manifest_reference.json', dict(
        location=str((run_dir / 'train_manifest.json').resolve()),
        selected_sha256=meta['data']['selected_sha256'],
        definition=meta['data']['fingerprint_definition']))
    print(f'导出真实记录：{destination}\nΔTop-1={summary["delta_top1_percentage_points"]:+.3f}个百分点，ΔTop-5={summary["delta_top5_percentage_points"]:+.3f}个百分点。')
    return summary
