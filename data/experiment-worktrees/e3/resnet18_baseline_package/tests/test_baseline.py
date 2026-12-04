import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from baseline.model import make_model
from baseline.data import build_data, validate_validation
from baseline.training import topk_counts
from baseline.utils import load_recipe

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def toy_data(root):
    for split, count in [('train', 4), ('val', 2)]:
        for label in range(6):
            folder = root / split / f'n{label:08d}'
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                Image.new('RGB', (48, 44), (label*35, index*40, 120)).save(folder / f'{index}.png')


class BaselineTests(unittest.TestCase):
    def test_exact_hf_architecture_without_downloading_weights(self):
        with patch('transformers.ResNetForImageClassification.from_pretrained', side_effect=AssertionError('No pretrained weights')):
            model = make_model()
        self.assertEqual(model.config.depths, [2, 2, 2, 2])
        self.assertEqual(model.config.hidden_sizes, [64, 128, 256, 512])
        self.assertEqual(model.config.layer_type, 'basic')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11689512)
        self.assertEqual(model.config.num_labels, 1000)

    def test_known_topk_counts(self):
        logits = torch.tensor([[6., 5., 4., 3., 2., 1.], [1., 2., 3., 4., 5., 6.]])
        self.assertEqual(topk_counts(logits, torch.tensor([0, 0])), (1, 1, 2))

    def test_fixed_subset_and_mapping_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            toy_data(root)
            recipe = load_recipe(ROOT / 'config_baseline.json')
            recipe.update(train_per_class=2, image_size=32, resize_size=40)
            a = build_data(root, recipe, formal=False)
            b = build_data(root, recipe, formal=False)
            self.assertEqual(len(a[0]), 12)
            self.assertEqual(a[2]['selected_sha256'], b[2]['selected_sha256'])
            recipe['seed'] += 1
            self.assertEqual(a[2]['selected_sha256'], build_data(root, recipe, formal=False)[2]['selected_sha256'])
            (root / 'val' / 'n00000005').rename(root / 'val' / 'wrong')
            with self.assertRaises(ValueError):
                build_data(root, recipe, formal=False)

    def test_formal_validation_rejects_tiny_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); toy_data(root)
            recipe = load_recipe(ROOT / 'config_baseline.json')
            with self.assertRaises(ValueError):
                build_data(root, recipe, formal=True)

    def test_invalid_recipe_is_rejected(self):
        recipe = json.loads((ROOT / 'config_baseline.json').read_text(encoding='utf-8'))
        for key, value in [('batch_size', 0), ('epochs', -1), ('image_size', 20), ('train_per_class', -1), ('workers', -2), ('lr', 0.)]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'bad.json'
                path.write_text(json.dumps(dict(recipe, **{key: value})), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_recipe(path)

    def test_160_and_224_forward_backward(self):
        for size in [160, 224]:
            model = make_model()
            logits = model(pixel_values=torch.randn(2, 3, size, size)).logits
            self.assertEqual(tuple(logits.shape), (2, 1000))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
            loss.backward()
            self.assertTrue(torch.isfinite(next(model.parameters()).grad).all())


if __name__ == '__main__':
    unittest.main()
