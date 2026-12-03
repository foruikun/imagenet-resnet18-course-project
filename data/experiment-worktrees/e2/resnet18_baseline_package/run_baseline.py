"""VS Code Run entry and CLI. Run without arguments for the Chinese menu."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
ROOT = Path(__file__).resolve().parent


def local_settings():
    path = ROOT / 'local_settings.json'
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}


def menu():
    print('\nResNet-18 baseline 训练包（随机初始化，不加载预训练权重）')
    print('1. 设置数据目录和实际执行人\n2. 检查环境及数据\n3. 人工小图冒烟测试（不需要数据）\n4. 真实图片少量批次测试\n5. 开始baseline训练\n6. 断点续训\n7. 独立评估最后一轮模型\n8. 整理官方原始tar归档\n0. 退出')
    choice = input('请选择编号：').strip()
    commands = {'1': 'configure', '2': 'check', '3': 'smoke', '4': 'real-smoke',
                '5': 'train', '6': 'resume', '7': 'eval', '8': 'prepare'}
    if choice == '0':
        return None
    if choice not in commands:
        raise ValueError('请输入0-8。')
    if choice == '1':
        data = input('数据根目录（下有train和val；不用填写到train内部）：').strip().strip('"')
        operator = input('实际执行人姓名：').strip()
        return ['configure', '--data', data, '--operator', operator]
    return [commands[choice]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['configure', 'doctor', 'check', 'smoke', 'real-smoke',
                                          'train', 'resume', 'eval', 'prepare'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--operator')
    parser.add_argument('--config', type=Path, default=ROOT / 'config_baseline.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--full-audit', action='store_true')
    parser.add_argument('--split', choices=['train', 'val', 'all'], default='all')
    args = parser.parse_args(argv)
    settings = local_settings()
    if args.command == 'configure':
        if args.data is None or not args.data.is_dir() or not args.operator or not args.operator.strip():
            parser.error('设置需要已存在的数据根目录和实际执行人姓名。')
        payload = dict(data_root=str(args.data.resolve()), operator=args.operator.strip())
        (ROOT / 'local_settings.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print('已保存本机设置（已加入.gitignore，不提交个人绝对路径）。'); return
    try:
        from baseline.utils import environment, load_recipe, select_device, write_json, git_version
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError(f'依赖尚未装好：{exc}。请先运行安装环境_4070Ti.bat，或按先看这里.md安装。') from exc
    cfg = load_recipe(args.config)
    if args.command == 'doctor':
        report = environment()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        write_json(ROOT / 'runs' / 'environment_check.json', report); return
    if args.command == 'smoke':
        from baseline.smoke import smoke
        smoke(); return
    value = str(args.data) if args.data is not None else settings.get('data_root')
    if not value:
        raise ValueError('请先通过菜单1设置数据目录，或使用--data。')
    root = Path(value).expanduser().resolve()
    if args.command == 'prepare':
        from torchvision.datasets import ImageNet
        print('将使用torchvision官方解析器整理已有归档；需要足够磁盘空间，不会下载数据。')
        for split in ['val', 'train'] if args.split == 'all' else [args.split]:
            dataset = ImageNet(root=str(root), split=split)
            print(f'{split}: {len(dataset)}张')
        return
    if args.command in {'check', 'real-smoke'}:
        from baseline.data import build_data, decode_audit
        training, validation, metadata, _ = build_data(root, cfg, formal=True)
        audit = decode_audit(training, validation, full=args.full_audit)
        evidence = dict(environment=environment(), data=metadata, audit=audit,
                        recipe=cfg, git=git_version(), formal_experiment=False)
        if args.command == 'real-smoke':
            import torch
            from torch.utils.data import Subset
            from baseline.model import make_model
            from baseline.training import loader, evaluate_model
            from baseline.utils import seed_all
            seed_all(cfg['seed'])
            device = select_device(allow_cpu=True)
            torch.set_num_threads(2)
            small_cfg = dict(cfg, batch_size=2, workers=0)
            def small(ds):
                n = min(8, len(ds))
                return Subset(ds, [i*len(ds)//n for i in range(n)])
            model = make_model().to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and cfg['amp']))
            model.train()
            for x, y in loader(small(training), small_cfg, True):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                    loss = torch.nn.functional.cross_entropy(model(pixel_values=x).logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('真实图像测试loss出现非有限值。')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            metrics = evaluate_model(model, small(validation), small_cfg, device)
            evidence.update(real_image_smoke_passed=True, training_images_checked=len(small(training)),
                            validation_images_checked=metrics['evaluated_images'],
                            smoke_device=str(device), note='Only a few batches; no course accuracy claim.')
        write_json(ROOT / 'runs' / 'preflight' / f'{args.command}.json', evidence)
        print(f'检查通过：训练{metadata["n_train"]}张，完整验证{metadata["n_val"]}张，类别{metadata["num_classes"]}个。')
        return
    device = select_device(allow_cpu=args.allow_cpu)
    out = args.out or ROOT / 'runs' / 'baseline'
    from baseline.training import train, evaluate_checkpoint
    if args.command == 'eval':
        checkpoint = args.checkpoint or ROOT / 'runs' / 'baseline' / 'last.pt'
        output = args.out or ROOT / 'runs' / 'baseline' / 'independent_eval.json'
        evaluate_checkpoint(root, checkpoint, output, device)
        return
    operator = args.operator or settings.get('operator')
    if not operator:
        raise ValueError('正式实验需要填写实际执行人；请用菜单1设置，或传入--operator 姓名。')
    train(root, cfg, out, device, formal=True, resume=args.command == 'resume',
          stop_after=args.stop_after, operator=operator)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    try:
        arguments = sys.argv[1:] if len(sys.argv) > 1 else menu()
        if arguments is not None:
            main(arguments)
    except KeyboardInterrupt:
        print('\n已中断；若已有last.pt，可从最后完整轮次续训。')
        raise SystemExit(130)
    except Exception as exc:
        print(f'\n运行未完成：{exc}', file=sys.stderr)
        if os.environ.get('BASELINE_DEBUG') == '1':
            import traceback
            traceback.print_exc()
        raise SystemExit(1)
