import json
import tempfile
import unittest
from pathlib import Path

from baseline.utils import ROOT
from e1.control import load_recipe, reference_b0, validate_control


class E1Tests(unittest.TestCase):
    def test_frozen_configurations_and_b0_guard(self):
        meta = reference_b0()['metadata']
        for suffix, saturation in (('', .2), ('_ablation', 0), ('_ablation_no_saturation', 0)):
            cfg = load_recipe(ROOT / f'config_e1{suffix}.json')
            self.assertEqual(cfg['color_jitter']['saturation'], saturation)
            self.assertEqual(cfg['color_jitter']['hue'], 0)
            self.assertTrue(validate_control(cfg, meta['data'], meta['environment'])['verified'])
        with self.assertRaisesRegex(ValueError, 'selected_sha256'):
            validate_control(cfg, dict(meta['data'], selected_sha256='wrong'), meta['environment'])

    def test_rejects_recipe_or_augmentation_changes(self):
        cfg = load_recipe()
        bad_configs = (dict(cfg, batch_size=32),
                       dict(cfg, color_jitter=dict(cfg['color_jitter'], hue=.1)),
                       dict(cfg, color_jitter=dict(cfg['color_jitter'], brightness=.5)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            for changed in bad_configs:
                path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_recipe(path)
