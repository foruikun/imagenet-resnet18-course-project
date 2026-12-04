"""Run the E1 ColorJitter experiment and its two frozen ablations."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parent


def make_model(_=0.):
    from baseline.model import make_model as make_b0
    return make_b0()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'smoke', 'train', 'resume', 'eval', 'export'))
    parser.add_argument('--config', type=Path, default=ROOT / 'config_e1.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--operator')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Trusted checkpoint for independent evaluation')
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    if args.command == 'smoke':
        from e1.smoke import smoke
        smoke()
        return

    from baseline.data import decode_audit
    from baseline.utils import environment, select_device, write_json
    from e1.control import STRENGTHS, load_recipe, source_fingerprint, validate_control
    from e1.data import build_data
    from e4.training import evaluate_checkpoint, train
    from run_baseline import local_settings

    recipe = load_recipe(args.config)
    out = args.run_dir or ROOT / 'runs' / recipe['experiment_id']
    if args.command == 'export':
        from e1.comparison import export
        destination, summary = export(out, recipe, args.export_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f'Exported to {destination}')
        return

    settings = local_settings()
    root = args.data or settings.get('data_root')
    if not root:
        parser.error('Provide --data or set data_root in local_settings.json.')
    if args.command == 'check':
        training, validation, data, _ = build_data(root, recipe)
        env = environment()
        control = validate_control(recipe, data, env)
        evidence = dict(recipe=recipe, control=control, environment=env, data=data,
                        audit=decode_audit(training, validation), formal_experiment=False)
        output = ROOT / 'runs' / 'e1_checks' / f'{recipe["experiment_id"]}.json'
        write_json(output, evidence)
        print(f'B0 recipe, GPU, inventories and sample decoding verified. Report: {output}')
        return

    device = select_device()
    if args.command == 'eval':
        evaluate_checkpoint(root, args.checkpoint or out / 'last.pt',
                            out / 'independent_eval.json', device, model_builder=make_model,
                            fingerprint=source_fingerprint, allowed_experiments=tuple(STRENGTHS),
                            expected_recipe=recipe)
        return
    operator = (args.operator or settings.get('operator', '')).strip()
    if not operator:
        parser.error('Provide the actual operator with --operator or local_settings.json.')
    train(root, recipe, out, device, resume=args.command == 'resume', stop_after=args.stop_after,
          operator=operator, model_builder=make_model, control_validator=validate_control,
          fingerprint=source_fingerprint, data_builder=build_data)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    main()
