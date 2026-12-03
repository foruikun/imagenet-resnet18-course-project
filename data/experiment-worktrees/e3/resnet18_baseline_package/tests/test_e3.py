import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from baseline.utils import ROOT, seed_all
from baseline.training import train as train_b0
from e3.control import load_recipe, validate_control, reference_b0, source_fingerprint
from e4.training import train, evaluate_checkpoint
from run_e3 import make_model
from tests.test_baseline import toy_data

torch.set_num_threads(2)


class E3Tests(unittest.TestCase):
    def test_control_and_smoothing_formula(self):
        cfg = load_recipe()
        ref = reference_b0()['metadata']
        self.assertTrue(validate_control(cfg, ref['data'], ref['environment'])['verified'])
        with self.assertRaises(ValueError):
            validate_control(dict(cfg, lr=.5), ref['data'], ref['environment'])
        x = torch.tensor([[1., 2., 3.], [4., 1., -1.]])
        y = torch.tensor([0, 2])
        expected = .9*F.cross_entropy(x, y) - .1*F.log_softmax(x, dim=1).mean()
        torch.testing.assert_close(F.cross_entropy(x, y, label_smoothing=.1), expected)

    def test_resume_eval_and_zero_smoothing_equal_b0(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            toy_data(root / 'data')
            cfg = load_recipe()
            cfg.update(train_per_class=2, image_size=32, resize_size=40, workers=0,
                       batch_size=4, epochs=2, lr=.01, lr_step=1, amp=False)
            kwargs = dict(formal=False, make_plots=False, model_builder=make_model,
                          control_validator=validate_control, fingerprint=source_fingerprint, label_smoothing=.1)
            full = train(root/'data', cfg, root/'full', torch.device('cpu'), **kwargs)
            train(root/'data', cfg, root/'resume', torch.device('cpu'), stop_after=1, **kwargs)
            train(root/'data', cfg, root/'resume', torch.device('cpu'), resume=True, **kwargs)
            a = torch.load(root/'full/last.pt', weights_only=False)
            b = torch.load(root/'resume/last.pt', weights_only=False)
            self.assertTrue(all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))
            checked = evaluate_checkpoint(root/'data', root/'full/last.pt', root/'eval.json', torch.device('cpu'),
                                          formal=False, model_builder=make_model, fingerprint=source_fingerprint,
                                          allowed_experiments=('E3',))
            self.assertEqual((checked['top1'], checked['top5']), (full['top1'], full['top5']))
            zero = dict(cfg, label_smoothing=0., experiment_id='E3_A0')
            train(root/'data', zero, root/'zero', torch.device('cpu'), **dict(kwargs, label_smoothing=0.))
            original = {k:v for k,v in zero.items() if k != 'label_smoothing'}
            train_b0(root/'data', original, root/'b0', torch.device('cpu'), formal=False, make_plots=False)
            a = torch.load(root/'zero/last.pt', weights_only=False)
            b = torch.load(root/'b0/last.pt', weights_only=False)
            self.assertTrue(all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))


if __name__ == '__main__':
    unittest.main()
