"""Exercise the E1 workflow with generated RGB PNGs on CPU."""
import tempfile
from pathlib import Path

import torch
from PIL import Image

from baseline.data import build_data as build_b0_data
from baseline.training import train as train_b0
from baseline.utils import ROOT, environment, seed_all, write_json
from e4.training import evaluate_checkpoint, loader, train
from run_e1 import make_model

from .control import load_recipe, source_fingerprint
from .data import build_data


def smoke():
    torch.set_num_threads(2)
    device = torch.device('cpu')
    with tempfile.TemporaryDirectory(prefix='course_e1_') as directory:
        root = Path(directory)
        data = root / 'data'
        for split, count in [('train', 4), ('val', 2)]:
            for label in range(6):
                folder = data / split / f'n{label:08d}'
                folder.mkdir(parents=True)
                for index in range(count):
                    image = Image.new('RGB', (48, 44))
                    image.putdata([(x*5, (y*5 + index*40) % 256, label*35)
                                   for y in range(44) for x in range(48)])
                    image.save(folder / f'{index}.png')
        small = dict(train_per_class=2, image_size=32, resize_size=40, workers=0,
                     batch_size=4, epochs=2, lr=.01, lr_step=1, amp=False)
        cfg = dict(load_recipe(), **small)
        zero = dict(load_recipe(ROOT / 'config_e1_ablation.json'), **small)
        b0 = {key: value for key, value in zero.items() if key != 'color_jitter'}
        b0['experiment_id'] = 'B0'
        original, val_b0, info_b0, manifest_b0 = build_b0_data(data, b0, False)
        active, val_e1, info, manifest = build_data(data, cfg, False)
        removed, val_a0, _, _ = build_data(data, zero, False)
        assert info == info_b0 and manifest == manifest_b0
        assert all(torch.equal(val_b0[i][0], validation[i][0])
                   for validation in (val_e1, val_a0) for i in range(len(val_b0)))

        def samples(dataset):
            seed_all(cfg['seed'])
            images = [dataset[index][0] for index in range(len(dataset))]
            return images, torch.get_rng_state()

        images_b0, rng_b0 = samples(original)
        images_a0, rng_a0 = samples(removed)
        images_e1, rng_e1 = samples(active)
        assert all(torch.equal(a, b) for a, b in zip(images_b0, images_a0))
        assert torch.equal(rng_b0, rng_a0)
        assert not torch.equal(images_b0[0], images_e1[0])
        assert not torch.equal(rng_b0, rng_e1)
        # Exercise Windows worker spawning with active ColorJitter.
        x, labels = next(iter(loader(active, dict(cfg, workers=2), shuffle=True)))
        assert x.shape == (4, 3, 32, 32) and len(labels) == 4

        options = dict(formal=False, operator='synthetic_test', model_builder=make_model,
                       fingerprint=source_fingerprint, data_builder=build_data, make_plots=False)
        full = train(data, cfg, root / 'full', device, **dict(options, make_plots=True))
        partial = train(data, cfg, root / 'resumed', device, stop_after=1, **options)
        resumed = train(data, cfg, root / 'resumed', device, resume=True, **options)
        assert partial['status'] == 'partial' and resumed['status'] == 'complete'
        assert len(resumed['metadata']['resume_events']) == 1

        def verify_weights(first, second):
            a = torch.load(first, map_location='cpu', weights_only=False)
            b = torch.load(second, map_location='cpu', weights_only=False)
            assert all(torch.equal(value, b['model'][key]) for key, value in a['model'].items())
            assert a['scheduler'] == b['scheduler']

        verify_weights(root / 'full/last.pt', root / 'resumed/last.pt')
        assert (root / 'full/final_model_state.pt').is_file()
        assert (root / 'full/curves.png').is_file()
        checked = evaluate_checkpoint(data, root / 'resumed/last.pt', root / 'eval.json', device,
                                      formal=False, model_builder=make_model,
                                      fingerprint=source_fingerprint, allowed_experiments=('E1',),
                                      expected_recipe=cfg)
        assert checked['evaluated_images'] == 12
        assert all(checked[key] == full[key] == resumed[key] for key in ('top1', 'top5', 'val_loss'))
        train(data, zero, root / 'zero', device, **options)
        train_b0(data, b0, root / 'b0', device, formal=False, make_plots=False)
        verify_weights(root / 'b0/last.pt', root / 'zero/last.pt')

    evidence = dict(status='passed', formal_experiment=False, environment=environment(),
                    validation_pixels_equal=True, jitter_changes_training_pixels=True,
                    a0_b0_rng_and_pixels_equal=True, a0_b0_weights_equal=True,
                    workers_2_batch=True, resumed_weights_equal=True,
                    independent_eval_matches=True, gpu_amp_tested=False)
    write_json(ROOT / 'runs' / 'e1_checks' / 'smoke.json', evidence)
    print('E1 synthetic CPU smoke passed.')
