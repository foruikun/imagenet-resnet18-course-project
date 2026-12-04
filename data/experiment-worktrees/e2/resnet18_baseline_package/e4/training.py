"""E4 adaptation of the frozen B0 engine (06adfe5); same SGD and evaluation."""
import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from baseline.data import build_data, build_validation, decode_audit
from .model import make_model
from baseline.utils import ROOT, digest, environment, git_version, seed_all, write_json
from .control import source_fingerprint, validate_control


def topk_counts(logits, labels):
    indices = logits.topk(min(5, logits.shape[1]), dim=1).indices
    correct = indices.eq(labels[:, None])
    return int(correct[:, :1].sum()), int(correct.any(dim=1).sum()), len(labels)


def worker_seed(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)


def loader(ds, recipe, shuffle=False, epoch=0):
    return DataLoader(ds, batch_size=recipe['batch_size'], shuffle=shuffle,
                      num_workers=recipe['workers'], drop_last=False,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(recipe['seed'] + epoch))


@torch.inference_mode()
def evaluate_model(model, ds, recipe, device, progress=False):
    model.eval()
    loss_sum = 0.
    a = b = total = 0
    started = time.perf_counter()
    for x, y in loader(ds, recipe):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(pixel_values=x).logits
        counts = topk_counts(logits, y)
        a += counts[0]; b += counts[1]; total += counts[2]
        loss_sum += nn.functional.cross_entropy(logits, y, reduction='sum').item()
        if progress:
            filled = int(30*total/len(ds))
            remaining = (time.perf_counter()-started)*(len(ds)-total)/total
            print(f'\rValidation [{"#" * filled}{"-" * (30-filled)}] {total}/{len(ds)} ({100*total/len(ds):.1f}%) ETA {remaining/60:.1f} min', end='', flush=True)
    if progress:
        print(flush=True)
    if not total:
        raise ValueError('验证集为空。')
    return dict(top1=100*a/total, top5=100*b/total, val_loss=loss_sum/total, evaluated_images=total)


def atomic_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_history(out, history):
    with (out / 'history.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)


def write_curves(out, history):
    # Plotting failure must not destroy the training checkpoint or its metrics.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        epochs = [row['epoch'] for row in history]
        axes[0].plot(epochs, [row['train_loss'] for row in history], label='Train CE')
        axes[0].plot(epochs, [row['val_loss'] for row in history], label='Val CE')
        axes[0].set_ylabel('Loss')
        for key in ['top1', 'top5']:
            axes[1].plot(epochs, [row[key] for row in history], label=key)
        axes[1].set_ylabel('Accuracy (%)')
        for ax in axes:
            ax.set_xlabel('Epoch'); ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); fig.savefig(out / 'curves.png', dpi=160); plt.close(fig)
    except ImportError as exc:
        (out / 'plot_note.txt').write_text(str(exc), encoding='utf-8')


def _compatible_versions(env):
    return {key: env[key] for key in ['torch', 'torchvision', 'transformers', 'cuda_build']}


def train(data_root, recipe, out, device, *, formal=True, resume=False,
          stop_after=None, operator='未填写', make_plots=True,
          model_builder=make_model, control_validator=validate_control,
          fingerprint=source_fingerprint, label_smoothing=0.,
          data_builder=build_data):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError('输出目录已有文件；续训请选resume，新实验请换--out，程序不会覆盖原结果。')
    if resume and not (out / 'last.pt').is_file():
        raise ValueError('找不到last.pt，不能续训。')
    if stop_after is not None and stop_after < 1:
        raise ValueError('--stop-after必须为正整数，表示本次最多完成到第几轮。')
    version = git_version(required=formal)
    sources = fingerprint()
    env = environment()
    if not formal and device.type == 'cpu':
        torch.set_num_threads(2)
    seed_all(recipe['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    training, validation, data, selected = data_builder(data_root, recipe, formal)
    audit = decode_audit(training, validation)
    control = control_validator(recipe, data, env) if formal else {'verified': False, 'scope': 'synthetic test'}
    model = model_builder(recipe.get('dropout_p', 0.)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'],
                                weight_decay=recipe['weight_decay'], foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=recipe['lr_step'], gamma=recipe['lr_gamma'])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and recipe['amp']))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    start = 0; elapsed = 0.; history = []
    meta = dict(experiment=recipe['experiment_id'], model_source='https://huggingface.co/microsoft/resnet-18',
                initialization='random; no pretrained weights', recipe=recipe, data=data,
                formal=formal, operator=operator, git=version, source=sources,
                environment=env, started_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint_rule='last_epoch', validation_precision='float32',
                deterministic_algorithms='warn_only', decode_audit=audit,
                resume_events=[], control=control, modification='classifier head Dropout only')
    if 'label_smoothing' in recipe:
        meta['modification'] = 'training cross-entropy label smoothing only'
    elif 'random_erasing' in recipe:
        meta['modification'] = 'training torchvision RandomErasing after ToTensor and Normalize only'
    elif 'color_jitter' in recipe:
        meta['modification'] = 'training ColorJitter before ToTensor and Normalize only'
    if resume:
        # Pickle is required for optimizer/RNG restoration; only trust your own checkpoint.
        state = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        previous = state['metadata']
        if previous['recipe'] != recipe or previous['data'] != data or previous['formal'] != formal:
            raise ValueError('拒绝续训：配置、数据清单或正式/测试模式改变。应开始新实验。')
        if previous['source']['sha256'] != sources['sha256']:
            raise ValueError('拒绝续训：模型/训练代码或依赖声明改变。应恢复原版本或开始新实验。')
        if _compatible_versions(previous['environment']) != _compatible_versions(env):
            raise ValueError('拒绝续训：torch、torchvision、transformers或CUDA构建版本改变。')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        # torch optimizer loads states to the parameters' device.
        scheduler.load_state_dict(state['scheduler']); scaler.load_state_dict(state['scaler'])
        start = state['epoch']; elapsed = state['elapsed_seconds']; history = state['history']
        meta = previous
        meta['resume_events'].append(dict(utc=datetime.now(timezone.utc).isoformat(),
                                         git=version, environment=env, operator=operator,
                                         resumed_after_epoch=start))
    end = recipe['epochs'] if stop_after is None else min(recipe['epochs'], stop_after)
    if end <= start:
        raise ValueError('本次没有剩余轮次；已完成的实验可直接独立评估。')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'metadata.json', meta)
    write_json(out / 'effective_recipe.json', recipe)
    write_json(out / 'train_manifest.json', dict(columns=['relative_path', 'class_index', 'file_size'],
                                                sha256=data['selected_sha256'], selected=selected))
    del selected
    log_path = out / 'console.log'
    def log(message):
        print(message, flush=True)
        with log_path.open('a', encoding='utf-8') as f:
            f.write(str(message) + '\n')
    log(f'设备={device}；训练={data["n_train"]}张；验证={data["n_val"]}张；batch={recipe["batch_size"]}；输入={recipe["image_size"]}；从第{start+1}轮开始。')
    invocation_started = time.perf_counter()
    try:
        for epoch in range(start, end):
            # Each epoch has its own random streams, including worker augmentation.
            # A resumed epoch-boundary run matches an uninterrupted run in the same environment.
            seed_all(recipe['seed'] + epoch)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            began = time.perf_counter()
            model.train()
            running_loss = 0.; seen = a = b = 0
            lr = optimizer.param_groups[0]['lr']
            batches = loader(training, recipe, shuffle=True, epoch=epoch)
            for step, (x, y) in enumerate(batches, 1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                    logits = model(pixel_values=x).logits
                    loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'第{epoch+1}轮第{step}批loss非有限值。')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                first, fifth, n = topk_counts(logits.detach(), y)
                a += first; b += fifth; seen += n; running_loss += loss.item()*n
                if step == 1 or step % recipe['log_every'] == 0 or step == len(batches):
                    log(f'epoch {epoch+1}/{recipe["epochs"]} | batch {step}/{len(batches)} | loss {running_loss/seen:.4f} | lr {lr:.6g}')
            metrics = evaluate_model(model, validation, recipe, device, progress=True)
            scheduler.step()
            seconds = time.perf_counter() - began
            elapsed += seconds
            peak = torch.cuda.max_memory_allocated(device)/2**30 if device.type == 'cuda' else 0.
            row = dict(epoch=epoch+1, lr=lr, train_loss=running_loss/seen,
                       train_top1=100*a/seen, train_top5=100*b/seen, **metrics,
                       epoch_seconds=seconds, peak_allocated_gib=peak)
            history.append(row)
            state = dict(format_version=1, epoch=epoch+1, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         elapsed_seconds=elapsed, history=history, metadata=meta,
                         rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                                  cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None))
            atomic_checkpoint(out / 'last.pt', state)
            save_history(out, history)
            result = dict(status='complete' if epoch+1 == recipe['epochs'] else 'partial',
                          formal=formal, epoch=epoch+1, top1=metrics['top1'], top5=metrics['top5'],
                          val_loss=metrics['val_loss'], evaluated_images=metrics['evaluated_images'],
                          elapsed_seconds=elapsed, training_time_definition='sum of train+validation epochs; excludes initial scans and checkpoint I/O',
                          checkpoint='last.pt', metadata=meta)
            write_json(out / 'result.json', result)
            with (out / 'experiment_record.csv').open('w', newline='', encoding='utf-8-sig') as f:
                factor = next((key for key in ('random_erasing', 'color_jitter', 'label_smoothing', 'dropout_p')
                               if key in recipe), 'dropout_p')
                factor_value = json.dumps(recipe[factor], sort_keys=True) if isinstance(recipe[factor], dict) else recipe[factor]
                fields = ['experiment_id', 'owner', 'operator', 'model', factor, 'seed', 'n_train', 'n_val', 'image_size',
                          'batch_size', 'epochs_completed', 'gpu', 'hours', 'top1', 'top5', 'commit', 'status', 'formal', 'source_sha256']
                writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
                writer.writerow(dict(experiment_id=recipe['experiment_id'], owner=recipe['owner'], operator=meta['operator'],
                                     model='HF ResNet-18 random init', **{factor: factor_value}, seed=recipe['seed'], n_train=data['n_train'], n_val=data['n_val'],
                                     image_size=recipe['image_size'], batch_size=recipe['batch_size'], epochs_completed=epoch+1,
                                     gpu=env['gpu']['name'] if env['gpu'] else 'CPU', hours=elapsed/3600,
                                     top1=metrics['top1'], top5=metrics['top5'], commit=meta['git']['commit'],
                                     status=result['status'], formal=formal, source_sha256=sources['sha256']))
            log(f'第{epoch+1}轮完成：Top-1={metrics["top1"]:.3f}% Top-5={metrics["top5"]:.3f}% 耗时={seconds/60:.2f}分钟 峰值已分配显存={peak:.2f}GiB')
        if end == recipe['epochs']:
            atomic_checkpoint(out / 'final_model_state.pt', dict(model=model.state_dict(), metadata=meta, epoch=end))
        if make_plots:
            write_curves(out, history)
        return result
    except BaseException as exc:
        write_json(out / 'interruption.json', dict(type=type(exc).__name__, message=str(exc),
                    utc=datetime.now(timezone.utc).isoformat(), last_completed_epoch=history[-1]['epoch'] if history else 0,
                    invocation_seconds=time.perf_counter()-invocation_started,
                    recovery='resume from last completed epoch; if no last.pt, choose a new output directory'))
        raise


def evaluate_checkpoint(data_root, checkpoint, output, device, *, formal=True,
                        model_builder=make_model, fingerprint=source_fingerprint,
                        allowed_experiments=('E4', 'E4_A0'), expected_recipe=None):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = state['metadata']
    if formal and not meta['formal']:
        raise ValueError('人工/开发测试checkpoint不能标作正式ImageNet结果。')
    if meta.get('experiment') not in allowed_experiments:
        raise ValueError('Checkpoint experiment is not supported by this entry point.')
    if expected_recipe is not None:
        if meta['recipe'] != expected_recipe:
            raise ValueError('Checkpoint配置与当前--config不一致，请核对配置文件。')
        if formal and state['epoch'] != expected_recipe['epochs']:
            raise ValueError('正式评估固定使用最后一轮checkpoint。')
    if meta['source']['sha256'] != fingerprint()['sha256']:
        raise ValueError('评估代码与训练时的来源摘要不一致，请使用对应版本。')
    ds = build_validation(data_root, meta['recipe'], meta['data'], formal)
    model = model_builder(meta['recipe'].get('dropout_p', 0.)).to(device); model.load_state_dict(state['model'])
    metrics = evaluate_model(model, ds, meta['recipe'], device, progress=True)
    result = dict(**metrics, formal=formal and meta['formal'], epoch=state['epoch'],
                  checkpoint=str(Path(checkpoint).resolve()), training_git=meta['git'],
                  evaluation_git=git_version(required=formal), environment=environment(),
                  data_sha256=meta['data']['validation_sha256'], checkpoint_rule='last_epoch',
                  recipe=meta['recipe'])
    write_json(output, result)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return result
