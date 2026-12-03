import copy
import json
import unittest
from pathlib import Path

import torch
from torch import nn

from baseline.model import make_model as make_b0
from baseline.utils import seed_all
from e4.model import make_model
from e4.control import load_recipe, reference_b0, validate_control, verify_b0_source

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class E4Tests(unittest.TestCase):
    def test_initial_parameters_and_keys_identical(self):
        seed_all(2026); b0 = make_b0()
        seed_all(2026); e4 = make_model(.2)
        self.assertEqual(list(b0.state_dict()), list(e4.state_dict()))
        self.assertTrue(all(torch.equal(value, e4.state_dict()[key]) for key, value in b0.state_dict().items()))
        self.assertEqual(sum(p.numel() for p in e4.parameters()), 11689512)

    def test_dropout_position_and_mode(self):
        model = make_model(.2)
        self.assertEqual(list(model.classifier._modules), ['0', 'dropout', '1'])
        self.assertIsInstance(model.classifier[1], nn.Dropout)
        x = torch.ones(1000)
        model.train(); self.assertTrue((model.classifier.dropout(x) == 0).any())
        model.eval(); self.assertTrue(torch.equal(model.classifier.dropout(x), x))

    def test_p0_train_and_p02_eval_equal_original(self):
        seed_all(2026); b0 = make_b0()
        seed_all(2026); p0 = make_model(0.)
        seed_all(2026); e4 = make_model(.2)
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            b0.train(); p0.train()
            self.assertTrue(torch.equal(b0(x).logits, p0(x).logits))
            # Training updated BatchNorm in those two models; align the eval states.
            e4.load_state_dict(b0.state_dict())
            b0.eval(); e4.eval()
            self.assertTrue(torch.equal(b0(x).logits, e4(x).logits))

    def test_frozen_recipe_only_adds_dropout(self):
        cfg = load_recipe(ROOT / 'config_e4.json')
        original = reference_b0()['metadata']['recipe']
        self.assertEqual({k: v for k, v in cfg.items() if k not in {'experiment_id', 'owner', 'dropout_p'}},
                         {k: v for k, v in original.items() if k not in {'experiment_id', 'owner'}})
        self.assertEqual(cfg['dropout_p'], .2)
        self.assertEqual(load_recipe(ROOT / 'config_e4_ablation.json')['dropout_p'], 0.)

    def test_control_rejects_data_recipe_or_framework_change(self):
        reference = reference_b0()
        cfg = load_recipe(ROOT / 'config_e4.json')
        data = reference['metadata']['data']
        env = reference['metadata']['environment']
        self.assertTrue(validate_control(cfg, data, env)['verified'])
        for kind in ['lr', 'seed', 'image_size']:
            changed = dict(cfg, **{kind: cfg[kind]*2})
            with self.assertRaises(ValueError):
                validate_control(changed, data, env)
        with self.assertRaises(ValueError):
            validate_control(cfg, dict(data, selected_sha256='wrong'), env)
        with self.assertRaises(ValueError):
            validate_control(cfg, data, dict(env, torch='wrong'))

    def test_b0_source_guard(self):
        self.assertTrue(verify_b0_source()['verified'])


if __name__ == '__main__':
    unittest.main()
