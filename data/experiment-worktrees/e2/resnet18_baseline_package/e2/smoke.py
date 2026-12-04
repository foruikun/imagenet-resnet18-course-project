"""CPU synthetic-image smoke test for E2 RandomErasing save, resume, eval and B0 parity."""
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from baseline.data import build_data as build_b0_data
from baseline.training import train as train_b0
from baseline.utils import ROOT, environment, seed_all, write_json
from e4.training import evaluate_checkpoint, loader, train
from run_e2 import make_model

from .control import STRENGTHS, load_recipe, source_fingerprint
from .data import build_data, transform_names


def _make_synthetic_dataset(data_dir):
    for split, count in [('train', 4), ('val', 2)]:
        for label in range(6):
            folder = data_dir / split / f'n{label:08d}'
            folder.mkdir(parents=True)
            for index in range(count):
                image = Image.new('RGB', (48, 44))
                image.putdata([
                    ((x * 5 + 31) % 256, (y * 5 + index * 40 + 17) % 256, (label * 35 + 47) % 256)
                    for y in range(44) for x in range(48)
                ])
                image.save(folder / f'{index}.png')


def _assert_state_equal(first_path, second_path):
    a = torch.load(first_path, map_location='cpu', weights_only=False)
    b = torch.load(second_path, map_location='cpu', weights_only=False)
    assert list(a['model']) == list(b['model']), 'Model state_dict keys differ.'
    assert all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()), 'Model weights differ.'
    assert a['scheduler'] == b['scheduler'], 'Scheduler state differs.'


def smoke(output=None):
    torch.set_num_threads(2)
    device = torch.device('cpu')
    with tempfile.TemporaryDirectory(prefix='course_e2_') as directory:
        root = Path(directory)
        data = root / 'data'
        _make_synthetic_dataset(data)

        small = dict(train_per_class=2, image_size=32, resize_size=40, workers=0,
                     batch_size=4, epochs=2, lr=0.01, lr_step=1, amp=False, log_every=50)
        cfg = dict(load_recipe(ROOT / 'config_e2.json'), **small)
        zero = dict(load_recipe(ROOT / 'config_e2_ablation.json'), **small)
        p025 = dict(load_recipe(ROOT / 'config_e2_ablation_p025.json'), **small)
        b0 = {key: value for key, value in zero.items() if key != 'random_erasing'}
        b0['experiment_id'] = 'B0'

        original, val_b0, info_b0, manifest_b0 = build_b0_data(data, b0, False)
        active, val_e2, info_e2, manifest_e2 = build_data(data, cfg, False)
        removed, val_a0, _, _ = build_data(data, zero, False)
        medium, val_a25, _, _ = build_data(data, p025, False)

        assert info_e2 == info_b0 and manifest_e2 == manifest_b0
        assert transform_names(active.dataset.transform) == [
            'RandomResizedCrop', 'RandomHorizontalFlip', 'ToTensor', 'Normalize', 'RandomErasing'
        ]
        assert transform_names(medium.dataset.transform) == [
            'RandomResizedCrop', 'RandomHorizontalFlip', 'ToTensor', 'Normalize', 'RandomErasing'
        ]
        assert transform_names(removed.dataset.transform) == [
            'RandomResizedCrop', 'RandomHorizontalFlip', 'ToTensor', 'Normalize'
        ]
        for validation in (val_e2, val_a0, val_a25):
            assert transform_names(validation.transform) == ['Resize', 'CenterCrop', 'ToTensor', 'Normalize']
            assert all(torch.equal(val_b0[i][0], validation[i][0]) for i in range(len(val_b0)))

        def sample_and_rng(dataset):
            seed_all(cfg['seed'])
            images = [dataset[i][0] for i in range(len(dataset))]
            return images, torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy()

        images_b0, torch_b0, py_b0, np_b0 = sample_and_rng(original)
        images_a0, torch_a0, py_a0, np_a0 = sample_and_rng(removed)
        images_e2, torch_e2, _, _ = sample_and_rng(active)

        # Verify p=0 restores B0 tensors AND consumes zero extra RNG.
        assert all(torch.equal(a, b) for a, b in zip(images_b0, images_a0))
        assert torch.equal(torch_b0, torch_a0)
        assert py_b0 == py_a0
        assert np.array_equal(np_b0, np_a0)

        # Verify raw RandomErasing(p=0) WOULD advance torch RNG (justifying skipping it).
        seed_all(cfg['seed'])
        before_raw = torch.get_rng_state()
        raw_zero_erasing = T.RandomErasing(p=0.0, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0.0)
        _ = raw_zero_erasing(images_b0[0].clone())
        raw_p0_consumes_rng = not torch.equal(before_raw, torch.get_rng_state())
        assert raw_p0_consumes_rng

        # Verify active E2 changes at least one training tensor and keeps shape/finiteness.
        assert any(not torch.equal(a, b) for a, b in zip(images_b0, images_e2))
        assert not torch.equal(torch_b0, torch_e2)
        for img in images_e2:
            assert img.shape == (3, 32, 32) and img.dtype == torch.float32 and bool(torch.isfinite(img).all())

        # Verify Windows spawn path (workers=2) with active RandomErasing.
        batch_x, batch_y = next(iter(loader(active, dict(cfg, workers=2), shuffle=True)))
        assert batch_x.shape == (4, 3, 32, 32) and len(batch_y) == 4 and bool(torch.isfinite(batch_x).all())

        options = dict(formal=False, operator='synthetic_test', model_builder=make_model,
                       fingerprint=source_fingerprint, data_builder=build_data, make_plots=False)
        full = train(data, cfg, root / 'full', device, **dict(options, make_plots=True))
        partial = train(data, cfg, root / 'resumed', device, stop_after=1, **options)
        resumed = train(data, cfg, root / 'resumed', device, resume=True, **options)
        assert partial['status'] == 'partial' and resumed['status'] == 'complete'
        assert len(resumed['metadata']['resume_events']) == 1
        _assert_state_equal(root / 'full' / 'last.pt', root / 'resumed' / 'last.pt')

        required = ['last.pt', 'final_model_state.pt', 'metadata.json', 'effective_recipe.json',
                    'train_manifest.json', 'history.csv', 'experiment_record.csv', 'result.json',
                    'curves.png', 'console.log']
        assert all((root / 'full' / name).is_file() for name in required)

        # Independent evaluation matches training final-epoch metrics and enforces guards.
        checked = evaluate_checkpoint(
            data, root / 'full' / 'last.pt', root / 'eval.json', device,
            formal=False, model_builder=make_model, fingerprint=source_fingerprint,
            allowed_experiments=tuple(STRENGTHS), expected_recipe=cfg,
        )
        assert checked['top1'] == full['top1'] and checked['top5'] == full['top5']
        assert checked['evaluated_images'] == 12
        try:
            evaluate_checkpoint(
                data, root / 'full' / 'last.pt', root / 'formal_eval.json', device,
                formal=True, model_builder=make_model, fingerprint=source_fingerprint,
                allowed_experiments=tuple(STRENGTHS), expected_recipe=cfg,
            )
        except ValueError:
            pass
        else:
            raise AssertionError('Synthetic checkpoint must be rejected in formal mode.')

        # End-to-end training parity: E2_A0 (p=0) == original B0 training.
        train(data, zero, root / 'e2_a0', device, **options)
        train_b0(data, b0, root / 'b0', device, formal=False, operator='synthetic_test', make_plots=False)
        _assert_state_equal(root / 'e2_a0' / 'last.pt', root / 'b0' / 'last.pt')

        evidence = dict(
            status='passed',
            formal_experiment=False,
            dataset='synthetic RGB PNGs, NOT ImageNet',
            environment=environment(),
            transform_order_verified=True,
            validation_unchanged=True,
            output_shape_and_finiteness_verified=True,
            p0_tensors_and_rng_equal_b0=True,
            raw_random_erasing_p0_consumes_rng=raw_p0_consumes_rng,
            p0_training_weights_equal_b0=True,
            active_erasing_modifies_train_only=True,
            windows_workers_2_verified=True,
            save_resume_weights_equal=True,
            independent_eval_matches=True,
            reject_synthetic_formal=True,
            gpu_amp_tested=False,
            real_imagenet_verified=False,
        )
    target = Path(output) if output else ROOT / 'runs' / 'e2_checks' / 'smoke.json'
    write_json(target, evidence)
    print('E2 人工图像 CPU 冒烟测试通过（非正式 ImageNet 实验结果）。证据：', target, flush=True)
    return evidence
