"""Integration tests on generated RGB files, NEVER ImageNet results."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from .training import train, evaluate_checkpoint, loader
from .utils import ROOT, load_recipe, write_json, environment
from .data import build_data


def smoke(output=None):
    torch.set_num_threads(2)
    device = torch.device('cpu')
    with tempfile.TemporaryDirectory(prefix='hf_resnet18_smoke_') as directory:
        root = Path(directory)
        data = root / 'data'
        for split, count in [('train', 4), ('val', 2)]:
            for label in range(6):
                folder = data / split / f'n{label:08d}'
                folder.mkdir(parents=True)
                for index in range(count):
                    Image.new('RGB', (48, 44), (label*35, index*40, 120)).save(folder / f'{index}.png')
        cfg = load_recipe()
        cfg.update(train_per_class=2, image_size=32, resize_size=40, workers=0,
                   batch_size=4, epochs=2, lr=.01, lr_step=1, amp=False, log_every=50)
        full = train(data, cfg, root / 'full', device, formal=False, make_plots=True, operator='synthetic_test')
        first = train(data, cfg, root / 'resume', device, formal=False, stop_after=1,
                      make_plots=False, operator='synthetic_test')
        assert first['status'] == 'partial'
        resumed = train(data, cfg, root / 'resume', device, formal=False, resume=True,
                        make_plots=False, operator='synthetic_test')
        a = torch.load(root / 'full/last.pt', weights_only=False, map_location='cpu')
        b = torch.load(root / 'resume/last.pt', weights_only=False, map_location='cpu')
        assert all(torch.equal(a['model'][key], b['model'][key]) for key in a['model']), 'Resume weights differ'
        assert a['scheduler'] == b['scheduler']
        del a, b
        independent = evaluate_checkpoint(data, root / 'full/last.pt', root / 'evaluation.json', device, formal=False)
        assert independent['top1'] == full['top1'] and independent['top5'] == full['top5']
        assert independent['evaluated_images'] == 12
        try:
            evaluate_checkpoint(data, root / 'full/last.pt', root / 'invalid.json', device, formal=True)
        except ValueError:
            pass
        else:
            raise AssertionError('Synthetic checkpoint accepted as formal')
        changed = dict(cfg, lr=.02)
        try:
            train(data, changed, root / 'resume', device, formal=False, resume=True, make_plots=False)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed recipe accepted for resume')
        from .utils import source_fingerprint
        altered_source = dict(source_fingerprint(), sha256='changed-for-test')
        with patch('baseline.training.source_fingerprint', return_value=altered_source):
            try:
                train(data, cfg, root / 'resume', device, formal=False, resume=True, make_plots=False)
            except ValueError:
                pass
            else:
                raise AssertionError('Changed code accepted for resume')
        # Windows spawn path: top-level worker initializer and pickleable transforms.
        training, _, _, _ = build_data(data, cfg, formal=False)
        x, y = next(iter(loader(training, dict(cfg, workers=2))))
        assert x.shape == (4, 3, 32, 32) and len(y) == 4
        assert (root / 'full' / 'curves.png').is_file()
        required = ['last.pt', 'final_model_state.pt', 'metadata.json', 'effective_recipe.json',
                    'train_manifest.json', 'history.csv', 'experiment_record.csv', 'result.json', 'console.log']
        assert all((root / 'full' / name).is_file() for name in required)
        validation_image = next((data / 'val').rglob('*.png'))
        with validation_image.open('ab') as f:
            f.write(b'content-size-change-for-test')
        try:
            evaluate_checkpoint(data, root / 'full/last.pt', root / 'wrong_val.json', device, formal=False)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed val inventory accepted')
        evidence = dict(status='passed', data='synthetic RGB files, NOT ImageNet', environment=environment(),
                        random_initialization=True, train_save_evaluate=True,
                        resume_all_model_tensors_equal=True, resume_scheduler_equal=True,
                        independent_evaluation_matches=True, reject_synthetic_formal=True,
                        reject_changed_recipe_resume=True, windows_workers_2=True,
                        reject_changed_source_resume=True, reject_changed_validation=True,
                        csv_json_curve_outputs=True, gpu_amp_tested=False)
    target = output or ROOT / 'runs' / 'smoke_evidence.json'
    write_json(target, evidence)
    print('冒烟测试通过；这是人工图像代码检查，不是ImageNet实验结果。证据：', target)
    return evidence
