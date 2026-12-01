"""Train and independently evaluate E3 label smoothing against frozen B0."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ROOT = Path(__file__).resolve().parent


def make_model(_=0.):
    from baseline.model import make_model as make_b0
    return make_b0()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'real-smoke', 'train', 'resume', 'eval', 'compare'])
    parser.add_argument('--config', type=Path, default=ROOT / 'config_e3.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--operator')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    from baseline.utils import environment, select_device, seed_all, write_json
    from baseline.data import build_data, decode_audit
    from e3.control import load_recipe, validate_control, source_fingerprint
    from e4.training import train, evaluate_checkpoint, loader, evaluate_model
    from run_baseline import local_settings
    cfg = load_recipe(args.config)
    settings = local_settings()
    root = args.data or settings.get('data_root')
    if not root:
        raise ValueError('Set the ImageFolder data root in local_settings.json')
    out = args.run_dir or ROOT / 'runs' / cfg['experiment_id']
    if args.command in ('check', 'real-smoke'):
        training, validation, data, _ = build_data(root, cfg, formal=True)
        evidence = dict(control=validate_control(cfg, data, environment()),
                        audit=decode_audit(training, validation), formal_experiment=False)
        if args.command == 'real-smoke':
            import torch
            from torch.utils.data import Subset
            seed_all(cfg['seed'])
            device = select_device()
            model = make_model().to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'])
            small_cfg = dict(cfg, workers=0, batch_size=2)
            model.train()
            sample = Subset(training, [i*len(training)//8 for i in range(8)])
            for x, y in loader(sample, small_cfg, True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=cfg['amp']):
                    loss = torch.nn.functional.cross_entropy(model(x.to(device)).logits, y.to(device),
                                                            label_smoothing=cfg['label_smoothing'])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss in E3 smoke test')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            checked = evaluate_model(model, Subset(validation, [i*len(validation)//8 for i in range(8)]), small_cfg, device)
            evidence.update(real_image_smoke=True, checked_train=8, checked_val=checked['evaluated_images'])
        write_json(ROOT / 'runs' / 'e3_checks' / f'{args.command}.json', evidence)
        print('E3 checks passed', flush=True)
        return
    if args.command == 'compare':
        from e3.comparison import compare_and_export
        compare_and_export(out)
        return
    device = select_device()
    if args.command == 'eval':
        evaluate_checkpoint(root, out / 'last.pt', out / 'independent_eval.json', device,
                            model_builder=make_model, fingerprint=source_fingerprint,
                            allowed_experiments=('E3', 'E3_A0', 'E3_A05'))
        return
    operator = args.operator or settings.get('operator')
    if not operator:
        raise ValueError('Actual operator is required')
    train(root, cfg, out, device, resume=args.command == 'resume', stop_after=args.stop_after,
          operator=operator, model_builder=make_model, control_validator=validate_control,
          fingerprint=source_fingerprint, label_smoothing=cfg['label_smoothing'])


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    main()
