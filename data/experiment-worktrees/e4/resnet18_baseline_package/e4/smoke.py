"""Optional recipient-side CPU smoke; no real E4 result is produced."""
import tempfile
from pathlib import Path

import torch
from PIL import Image

from baseline.training import train as train_original
from baseline.utils import ROOT, write_json
from .control import load_recipe
from .training import train, evaluate_checkpoint


def smoke():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='course_e4_test_') as folder:
        root = Path(folder); data = root / 'data'
        for split, count in [('train', 4), ('val', 2)]:
            for label in range(6):
                dest = data / split / f'n{label:08d}'
                dest.mkdir(parents=True)
                for index in range(count):
                    Image.new('RGB', (48, 44), (label*35, index*40, 120)).save(dest / f'{index}.png')
        cfg = load_recipe()
        cfg.update(train_per_class=2, image_size=32, resize_size=40, workers=0,
                   batch_size=4, epochs=2, lr=.01, lr_step=1, amp=False, log_every=50)
        device = torch.device('cpu')
        complete = train(data, cfg, root / 'e4_full', device, formal=False, make_plots=False)
        train(data, cfg, root / 'e4_resume', device, formal=False, stop_after=1, make_plots=False)
        train(data, cfg, root / 'e4_resume', device, formal=False, resume=True, make_plots=False)
        a = torch.load(root / 'e4_full/last.pt', weights_only=False, map_location='cpu')
        b = torch.load(root / 'e4_resume/last.pt', weights_only=False, map_location='cpu')
        assert all(torch.equal(value, b['model'][key]) for key, value in a['model'].items())
        del a, b
        checked = evaluate_checkpoint(data, root / 'e4_full/last.pt', root / 'eval.json', device, formal=False)
        assert checked['top1'] == complete['top1'] and checked['top5'] == complete['top5']
        p0 = dict(cfg, dropout_p=0., experiment_id='E4_A0')
        original = {key: value for key, value in p0.items() if key != 'dropout_p'}
        original.update(experiment_id='B0')
        train(data, p0, root / 'p0', device, formal=False, make_plots=False)
        train_original(data, original, root / 'b0', device, formal=False, make_plots=False)
        a = torch.load(root / 'p0/last.pt', weights_only=False, map_location='cpu')
        b = torch.load(root / 'b0/last.pt', weights_only=False, map_location='cpu')
        assert all(torch.equal(value, b['model'][key]) for key, value in a['model'].items())
        evidence = dict(status='passed', formal_experiment=False, dataset='synthetic, not ImageNet',
                        e4_resume_weights_equal=True, e4_independent_eval_equal=True,
                        p0_training_equals_original_b0=True, gpu_amp_tested=False)
    write_json(ROOT / 'runs' / 'e4_checks' / 'smoke.json', evidence)
    print('人工图像CPU测试通过；不能作为E4正式实验结果。')
