"""Run the E2 RandomErasing experiment and its frozen ablation configurations."""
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
    parser.add_argument('command', choices=('check', 'smoke', 'real-smoke', 'train', 'resume', 'eval', 'export'))
    parser.add_argument('--config', type=Path, default=ROOT / 'config_e2.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--operator')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Trusted checkpoint for independent evaluation')
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()

    if args.command == 'smoke':
        from e2.smoke import smoke
        smoke()
        return

    from baseline.data import decode_audit
    from baseline.utils import environment, seed_all, select_device, write_json
    from e2.control import STRENGTHS, load_recipe, source_fingerprint, validate_control
    from e2.data import build_data, transform_names
    from e4.training import evaluate_checkpoint, evaluate_model, loader, train
    from run_baseline import local_settings

    recipe = load_recipe(args.config)
    out = args.run_dir or ROOT / 'runs' / recipe['experiment_id']
    if args.command == 'export':
        from e2.comparison import export
        destination, summary = export(out, recipe, args.export_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f'Exported to {destination}')
        return

    settings = local_settings()
    root = args.data or settings.get('data_root')
    if not root:
        parser.error('请通过 --data 提供 ImageFolder 数据根目录，或在 local_settings.json 中设置 data_root。')

    if args.command in ('check', 'real-smoke'):
        training, validation, data, _ = build_data(root, recipe, formal=True)
        env = environment()
        control = validate_control(recipe, data, env)
        evidence = dict(
            recipe=recipe,
            control=control,
            environment=env,
            data=data,
            train_transforms=transform_names(training.dataset.transform),
            val_transforms=transform_names(validation.transform),
            audit=decode_audit(training, validation),
            formal_experiment=False,
        )
        if args.command == 'real-smoke':
            import torch
            from torch.utils.data import Subset
            seed_all(recipe['seed'])
            device = select_device()
            model = make_model().to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
            scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and recipe['amp']))
            small_cfg = dict(recipe, workers=0, batch_size=2)
            model.train()
            sample = Subset(training, [i * len(training) // 8 for i in range(8)])
            for x, y in loader(sample, small_cfg, True):
                if tuple(x.shape[1:]) != (3, recipe['image_size'], recipe['image_size']) or not torch.isfinite(x).all():
                    raise ValueError('E2 预处理输出张量尺寸或数值有限性异常。')
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                    loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(device)).logits, y.to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError('E2 真实图像冒烟测试出现非有限 loss。')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            checked = evaluate_model(
                model,
                Subset(validation, [i * len(validation) // 8 for i in range(8)]),
                small_cfg,
                device,
                progress=True,
            )
            evidence.update(real_image_smoke=True, checked_train=8, checked_val=checked['evaluated_images'])
        output = ROOT / 'runs' / 'e2_checks' / f'{recipe["experiment_id"]}_{args.command}.json'
        write_json(output, evidence)
        print(f'E2 {args.command} 通过。报告：{output}', flush=True)
        return

    device = select_device()
    if args.command == 'eval':
        evaluate_checkpoint(
            root,
            args.checkpoint or out / 'last.pt',
            out / 'independent_eval.json',
            device,
            model_builder=make_model,
            fingerprint=source_fingerprint,
            allowed_experiments=tuple(STRENGTHS),
            expected_recipe=recipe,
        )
        return

    operator = (args.operator or settings.get('operator', '')).strip()
    if not operator:
        parser.error('正式训练/续训必须通过 --operator 或 local_settings.json 提供实际执行人。')
    train(
        root,
        recipe,
        out,
        device,
        resume=(args.command == 'resume'),
        stop_after=args.stop_after,
        operator=operator,
        model_builder=make_model,
        control_validator=validate_control,
        fingerprint=source_fingerprint,
        data_builder=build_data,
    )


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    main()
