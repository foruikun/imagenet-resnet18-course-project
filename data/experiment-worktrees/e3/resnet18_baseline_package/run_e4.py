"""E4 Dropout entry; original run_baseline.py remains unchanged."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ROOT = Path(__file__).resolve().parent


def menu():
    print('\nE4：余墨涵 / 分类头Dropout(p=0.2)')
    print('1. 检查环境和与B0的对照条件\n2. CPU人工图像测试\n3. 真实图片少量批次测试\n4. 开始E4正式训练\n5. E4断点续训\n6. 独立评估E4\n7. 比较B0并导出Git记录\n8. 设置本机数据目录和实际执行人\n0. 退出')
    option = input('请选择：').strip()
    if option == '0':
        return None
    actions = {'1': 'check', '2': 'smoke', '3': 'real-smoke', '4': 'train', '5': 'resume', '6': 'eval', '7': 'compare'}
    if option == '8':
        from run_baseline import main
        root = input('包含train/val的数据根目录：').strip().strip('"')
        operator = input('实际执行人姓名（不要把负责人当作执行人自动填写）：').strip()
        main(['configure', '--data', root, '--operator', operator])
        return None
    if option not in actions:
        raise ValueError('请输入0-8。')
    return [actions[option]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'smoke', 'real-smoke', 'train', 'resume', 'eval', 'compare'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--ablation', action='store_true', help='p=0去除改动组；不强制重复已存在B0')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--operator')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--allow-cpu', action='store_true', help='仅独立评估可使用CPU；正式训练固定B0设备')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args(argv)
    from e4.control import load_recipe, validate_control
    from baseline.utils import environment, select_device, write_json
    cfg = load_recipe(args.config or ROOT / ('config_e4_ablation.json' if args.ablation else 'config_e4.json'))
    run_dir = args.run_dir or ROOT / 'runs' / cfg['experiment_id']
    if args.command == 'smoke':
        from e4.smoke import smoke
        smoke(); return
    if args.command == 'compare':
        from e4.comparison import compare_and_export
        compare_and_export(run_dir, args.export_dir or ROOT.parent / 'records' / cfg['experiment_id'])
        return
    from run_baseline import local_settings
    settings = local_settings()
    root = args.data or settings.get('data_root')
    if not root:
        raise ValueError('尚未设置数据路径；可沿用B0的local_settings.json，或传--data，或运行菜单8。')
    root = Path(root).resolve()
    if args.command in {'check', 'real-smoke'}:
        from baseline.data import build_data, decode_audit
        training, validation, data, _ = build_data(root, cfg, formal=True)
        control = validate_control(cfg, data, environment())
        audit = decode_audit(training, validation)
        evidence = dict(control=control, audit=audit, environment=environment(), formal_experiment=False)
        if args.command == 'real-smoke':
            import torch
            from torch.utils.data import Subset
            from baseline.utils import seed_all
            from e4.model import make_model
            from e4.training import loader, evaluate_model
            device = select_device()
            seed_all(cfg['seed'])
            model = make_model(cfg['dropout_p']).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            small_cfg = dict(cfg, workers=0, batch_size=2)
            scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'])
            def small(ds):
                return Subset(ds, [i*len(ds)//8 for i in range(8)])
            model.train()
            for x, y in loader(small(training), small_cfg, True):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=cfg['amp']):
                    loss = torch.nn.functional.cross_entropy(model(x).logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('真实图片测试loss异常。')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            result = evaluate_model(model, small(validation), small_cfg, device)
            evidence.update(real_image_smoke=True, checked_train=8, checked_val=result['evaluated_images'])
        write_json(ROOT / 'runs' / 'e4_checks' / f'{args.command}.json', evidence)
        print('检查通过：相同B0配方、固定10万训练图、完整5万验证图及框架/GPU。')
        return
    device = select_device(allow_cpu=args.allow_cpu)
    from e4.training import train, evaluate_checkpoint
    if args.command == 'eval':
        evaluate_checkpoint(root, args.checkpoint or run_dir / 'last.pt', run_dir / 'independent_eval.json', device)
        return
    operator = args.operator or settings.get('operator')
    if not operator:
        raise ValueError('正式训练需要实际执行人；请通过菜单8设置，或传--operator。')
    train(root, cfg, run_dir, device, formal=True, resume=args.command == 'resume',
          stop_after=args.stop_after, operator=operator)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    try:
        arguments = sys.argv[1:] if len(sys.argv) > 1 else menu()
        if arguments is not None:
            main(arguments)
    except KeyboardInterrupt:
        print('\n已中断；有last.pt可从最后完整轮次续训。')
        raise SystemExit(130)
    except Exception as exc:
        print(f'\nE4未完成：{exc}', file=sys.stderr)
        if os.environ.get('BASELINE_DEBUG') == '1':
            import traceback
            traceback.print_exc()
        raise SystemExit(1)
