import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from baseline.data import MEAN, STD, build_data as build_b0_data, transforms_for
from baseline.model import make_model as make_b0
from baseline.utils import ROOT, seed_all, write_json
from e2.comparison import export
from e2.control import STRENGTHS, load_recipe, reference_b0, validate_control
from e2.data import attach_random_erasing, build_data, transform_names
from e4.control import verify_b0_source
from e4.training import evaluate_model

torch.set_num_threads(2)


class E2Tests(unittest.TestCase):
    def test_frozen_configs_match_b0_and_strengths(self):
        b0 = reference_b0()
        meta = b0['metadata']
        self.assertEqual(b0['top1'], 43.578)
        self.assertEqual(b0['top5'], 68.528)
        expected = [
            ('config_e2.json', 'E2', 0.5),
        ]
        for filename, exp_id, prob in expected:
            cfg = load_recipe(ROOT / filename)
            self.assertEqual(cfg['experiment_id'], exp_id)
            self.assertEqual(cfg['owner'], '范博文')
            self.assertEqual(cfg['random_erasing']['p'], prob)
            self.assertEqual(cfg['random_erasing']['scale'], [0.02, 0.33])
            self.assertEqual(cfg['random_erasing']['ratio'], [0.3, 3.3])
            self.assertEqual(cfg['random_erasing']['value'], 0.0)
            control = validate_control(cfg, meta['data'], meta['environment'])
            self.assertTrue(control['verified'])
            self.assertEqual(control['baseline_top1'], 43.578)
            self.assertEqual(control['baseline_top5'], 68.528)

    def test_b0_source_guard_intact(self):
        self.assertTrue(verify_b0_source()['verified'])

    def test_rejects_control_or_erasing_tampering(self):
        meta = reference_b0()['metadata']
        cfg = load_recipe(ROOT / 'config_e2.json')
        for bad_data in (
            dict(meta['data'], selected_sha256='wrong'),
            dict(meta['data'], validation_sha256='wrong'),
            dict(meta['data'], n_train=50000),
        ):
            with self.assertRaises(ValueError):
                validate_control(cfg, bad_data, meta['environment'])
        with self.assertRaises(ValueError):
            validate_control(cfg, meta['data'], dict(meta['environment'], torch='2.4.0'))
        bad_configs = (
            dict(cfg, batch_size=32),
            dict(cfg, lr=0.05),
            dict(cfg, seed=42),
            dict(cfg, epochs=30),
            dict(cfg, amp=False),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], p=0.3)),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], p=True)),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], scale=[0.5, 0.2])),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], ratio=[0.0, 3.3])),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], value=float('nan'))),
            dict(cfg, random_erasing=dict(cfg['random_erasing'], value='zeros')),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            for changed in bad_configs:
                path.write_text(json.dumps(changed, allow_nan=True), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_recipe(path)

    def test_transform_order_fill_value_shape_and_finiteness(self):
        cfg = load_recipe(ROOT / 'config_e2.json')
        train_tf = attach_random_erasing(transforms_for(cfg, training=True), cfg['random_erasing'])
        self.assertEqual(
            transform_names(train_tf),
            ['RandomResizedCrop', 'RandomHorizontalFlip', 'ToTensor', 'Normalize', 'RandomErasing'],
        )
        val_tf = transforms_for(cfg, training=False)
        self.assertEqual(transform_names(val_tf), ['Resize', 'CenterCrop', 'ToTensor', 'Normalize'])

        # Force p=1.0 to verify exact fill-value semantics after ToTensor + Normalize:
        # value=0.0 in normalized space equals ImageNet channel mean [0.485, 0.456, 0.406].
        forced = attach_random_erasing(
            transforms_for(cfg, training=True),
            {'p': 1.0, 'scale': [0.1, 0.2], 'ratio': [0.5, 2.0], 'value': 0.0},
        )
        img = Image.new('RGB', (256, 256), (255, 0, 128))
        seed_all(2026)
        out = forced(img)
        self.assertEqual(tuple(out.shape), (3, 224, 224))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

        # Un-erased pixels have non-zero normalized values for RGB (255, 0, 128).
        expected_bg = torch.tensor([(c / 255.0 - m) / s for c, m, s in zip((255, 0, 128), MEAN, STD)])
        erased_mask = (out == 0.0).all(dim=0)
        self.assertGreater(int(erased_mask.sum()), 0)
        self.assertLess(int(erased_mask.sum()), 224 * 224)
        # Re-denormalized erased pixels equal ImageNet per-channel MEAN.
        mean_t = torch.tensor(MEAN).view(3, 1, 1)
        std_t = torch.tensor(STD).view(3, 1, 1)
        denorm = out * std_t + mean_t
        erased_rgb = denorm[:, erased_mask]
        self.assertTrue(torch.allclose(erased_rgb, mean_t.view(3, 1).expand_as(erased_rgb), atol=1e-6))
        kept_norm = out[:, ~erased_mask]
        self.assertTrue(torch.allclose(kept_norm, expected_bg.view(3, 1).expand_as(kept_norm), atol=1e-5))

    def test_zero_prob_restores_b0_and_avoids_rng_consumption(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / 'data'
            for split, count in [('train', 3), ('val', 2)]:
                for label in range(4):
                    folder = data_dir / split / f'n{label:08d}'
                    folder.mkdir(parents=True)
                    for idx in range(count):
                        img = Image.new('RGB', (64, 64), (label * 50 + 10, idx * 60 + 20, 180))
                        img.save(folder / f'{idx}.png')

            small = dict(train_per_class=2, image_size=32, resize_size=40, workers=0, batch_size=2)
            cfg_e2 = dict(load_recipe(ROOT / 'config_e2.json'), **small)
            cfg_a0 = dict(cfg_e2, experiment_id='E2_A0', random_erasing=dict(cfg_e2['random_erasing'], p=0.0))  # unit-only B0 equivalence check
            cfg_b0 = {k: v for k, v in cfg_a0.items() if k != 'random_erasing'}
            cfg_b0['experiment_id'] = 'B0'

            ds_b0, val_b0, _, _ = build_b0_data(data_dir, cfg_b0, formal=False)
            ds_a0, val_a0, _, _ = build_data(data_dir, cfg_a0, formal=False)
            ds_e2, val_e2, _, _ = build_data(data_dir, cfg_e2, formal=False)

            self.assertNotIn('RandomErasing', transform_names(ds_a0.dataset.transform))
            self.assertNotIn('RandomErasing', transform_names(val_e2.transform))
            self.assertEqual(transform_names(val_b0.transform), transform_names(val_e2.transform))

            seed_all(2026)
            out_b0 = [ds_b0[i][0] for i in range(len(ds_b0))]
            rng_b0 = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())

            seed_all(2026)
            out_a0 = [ds_a0[i][0] for i in range(len(ds_a0))]
            rng_a0 = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())

            self.assertTrue(all(torch.equal(a, b) for a, b in zip(out_b0, out_a0)))
            self.assertTrue(torch.equal(rng_b0[0], rng_a0[0]))
            self.assertEqual(rng_b0[1], rng_a0[1])
            self.assertTrue(np.array_equal(rng_b0[2], rng_a0[2]))

            # Confirm raw torchvision RandomErasing(p=0) DOES consume torch RNG.
            seed_all(2026)
            before = torch.get_rng_state()
            T.RandomErasing(p=0.0)(torch.zeros(3, 32, 32))
            self.assertFalse(torch.equal(before, torch.get_rng_state()))

            # Validation outputs remain identical even when training RandomErasing is active.
            for i in range(len(val_b0)):
                self.assertTrue(torch.equal(val_b0[i][0], val_e2[i][0]))
                self.assertTrue(torch.equal(val_b0[i][0], val_a0[i][0]))

    def test_evaluation_progress_reports_count_percentage_and_eta(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / 'data'
            for split, count in [('train', 2), ('val', 3)]:
                for label in range(2):
                    folder = data_dir / split / f'n{label:08d}'
                    folder.mkdir(parents=True)
                    for idx in range(count):
                        Image.new('RGB', (40, 40), (label * 90, idx * 40, 100)).save(folder / f'{idx}.png')
            cfg = dict(load_recipe(ROOT / 'config_e2.json'), train_per_class=2, image_size=32,
                       resize_size=40, workers=0, batch_size=2)
            _, val_ds, _, _ = build_data(data_dir, cfg, formal=False)
            model = make_b0()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                metrics = evaluate_model(model, val_ds, cfg, torch.device('cpu'), progress=True)
            printed = buf.getvalue()
            self.assertEqual(metrics['evaluated_images'], 6)
            self.assertIn('6/6', printed)
            self.assertIn('100.0%', printed)
            self.assertIn('ETA', printed)

    def test_export_validates_and_writes_comparison(self):
        b0 = reference_b0()
        cfg = load_recipe(ROOT / 'config_e2.json')
        meta = dict(
            experiment='E2',
            recipe=cfg,
            data=b0['metadata']['data'],
            environment=b0['metadata']['environment'],
            operator='范博文',
            git={'commit': 'deadbeef', 'dirty': False},
            formal=True,
        )
        result = dict(
            status='complete',
            formal=True,
            epoch=90,
            top1=44.128,
            top5=69.028,
            val_loss=2.71,
            evaluated_images=50000,
            metadata=meta,
        )
        independent = dict(
            top1=44.128,
            top5=69.028,
            val_loss=2.71,
            evaluated_images=50000,
            formal=True,
            epoch=90,
            training_git=meta['git'],
            evaluation_git=meta['git'],
            data_sha256=meta['data']['validation_sha256'],
            checkpoint_rule='last_epoch',
            recipe=cfg,
        )
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / 'run'
            run_dir.mkdir()
            write_json(run_dir / 'result.json', result)
            write_json(run_dir / 'metadata.json', meta)
            write_json(run_dir / 'effective_recipe.json', cfg)
            write_json(run_dir / 'independent_eval.json', independent)
            for name in ('experiment_record.csv', 'history.csv', 'curves.png', 'console.log', 'train_manifest.json'):
                (run_dir / name).write_text('placeholder', encoding='utf-8')
            dest = Path(directory) / 'records' / 'E2'
            out_dir, summary = export(run_dir, cfg, destination=dest)
            self.assertEqual(out_dir, dest)
            self.assertTrue((dest / 'comparison.json').is_file())
            self.assertAlmostEqual(summary['delta_top1_pp'], 0.55, places=3)
            self.assertAlmostEqual(summary['delta_top5_pp'], 0.5, places=3)
            self.assertEqual(summary['random_erasing'], STRENGTHS['E2'])

            # Incomplete run must be rejected.
            write_json(run_dir / 'result.json', dict(result, status='partial', epoch=45))
            with self.assertRaises(ValueError):
                export(run_dir, cfg, destination=Path(directory) / 'records' / 'E2_bad')


if __name__ == '__main__':
    unittest.main()
