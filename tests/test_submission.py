import json
import tempfile
import unittest
from pathlib import Path

from submission.project import get_experiment, training_command, checked_output_path, build_summary,verify_official_labels

ROOT = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def test_only_five_experiments_are_supported(self):
        self.assertEqual(get_experiment('B0')['package'], ROOT / 'resnet18_baseline_package')
        self.assertEqual(get_experiment('E4')['package'].name, 'resnet18_baseline_package')
        for name in ['B4', 'E1_A0', 'E3_A05', 'E4_A0', '../E1', 'e1']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                get_experiment(name)

    def test_training_routes_to_correct_archived_entry_and_frozen_config(self):
        for name in ['B0', 'E1', 'E2', 'E3', 'E4']:
            with self.subTest(name=name):
                args = training_command(name, 'train', Path('D:/imagenet'), '实际执行人', ROOT/'outputs'/name)
                self.assertEqual(Path(args[1]).name, 'run_baseline.py' if name == 'B0' else f'run_{name.lower()}.py')
                self.assertIn(str(ROOT/'configs'/f'{name}.json'), args)
                self.assertIn('--out' if name == 'B0' else '--run-dir', args)
                self.assertIn('实际执行人', args)
                self.assertNotIn('--ablation', args)

    def test_output_cannot_overwrite_evidence_or_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for relative in ['records/new.json', 'data/new.json', 'resnet18_baseline_package/new.json', 'results/new.json']:
                with self.subTest(relative=relative), self.assertRaises(ValueError):
                    checked_output_path(root/relative, root=root)
            existing=root/'outputs/existing.json'
            existing.parent.mkdir();existing.write_text('original')
            with self.assertRaises(FileExistsError):checked_output_path(existing, root=root)
            self.assertEqual(existing.read_text(),'original')
            self.assertEqual(checked_output_path(root/'outputs/new.json',root=root),root/'outputs/new.json')

    def test_repository_root_cannot_be_used_as_resume_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):
                checked_output_path(root,root=root,allow_existing_directory=True)

    def test_official_layout_requires_checksum_verified_devkit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(ValueError,'MD5'):
                verify_official_labels(root,None)
            (root/'ILSVRC2012_devkit_t12.tar.gz').write_bytes(b'not official metadata')
            with self.assertRaisesRegex(ValueError,'MD5'):
                verify_official_labels(root,None)

    def test_summary_uses_recorded_metrics_and_keeps_actual_operator(self):
        rows=build_summary(ROOT)
        expected={'B0':(43.578,68.528,0.),'E1':(44.142,69.048,.564),
                  'E2':(43.414,68.494,-.164),'E3':(43.746,68.462,.168),'E4':(44.802,69.958,1.224)}
        self.assertEqual([r['experiment_id'] for r in rows],list(expected))
        for r in rows:
            self.assertEqual((r['top1'],r['top5'],r['delta_top1_pp']),expected[r['experiment_id']])
            self.assertEqual(r['training_operator'],'刘锦鹏')
            self.assertEqual((r['n_train'],r['n_val'],r['epochs'],r['seed']),(100000,50000,90,2026))
        self.assertEqual(rows[1]['reviewer'],'范博文')
        self.assertEqual(rows[3]['reviewer'],'余墨涵')

    def test_generated_table_is_complete_and_uses_original_training_duration(self):
        from submission.reporting import generate
        import csv
        with tempfile.TemporaryDirectory() as folder:
            generate(output=Path(folder),figures=False)
            with (Path(folder)/'experiments.csv').open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),5)
            original=json.loads((ROOT/'records/B0/result.json').read_text(encoding='utf-8-sig'))
            self.assertAlmostEqual(float(rows[0]['training_hours']),original['elapsed_seconds']/3600)
            self.assertTrue(all(r['extra_ablation_run']=='False' for r in rows))

    def test_original_b0_checkpoint_identity_and_wrong_experiment_rejection(self):
        from submission.project import validate_checkpoint_identity
        meta=json.loads((ROOT/'records/B0/metadata.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(meta['experiment'],'baseline')
        validate_checkpoint_identity(meta,'B0')
        with self.assertRaises(ValueError):validate_checkpoint_identity(meta,'E1')
        with self.assertRaises(ValueError):validate_checkpoint_identity(dict(meta,experiment='E1'),'B0')

    def test_incomplete_source_and_changed_recipe_are_rejected(self):
        import copy
        from submission.project import verify_recorded_sources
        meta=json.loads((ROOT/'data/experiment-worktrees/e4/records/E4/metadata.json').read_text(encoding='utf-8-sig'))
        empty=copy.deepcopy(meta);empty['source']['files']={}
        with self.assertRaises(ValueError):verify_recorded_sources('E4',metadata=empty)
        changed=copy.deepcopy(meta);changed['recipe']['lr']=9.9
        with self.assertRaises(ValueError):verify_recorded_sources('E4',metadata=changed)

    def test_default_checkpoint_hash_is_checked_independently_of_metadata(self):
        from submission.project import checkpoint_manifest_status
        info=get_experiment('E4')
        with self.assertRaises(ValueError):checkpoint_manifest_status('E4',info['checkpoint'],'0'*64)

    def test_json_publish_cannot_overwrite_a_concurrently_created_file(self):
        from submission.project import write_new_json
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'review.json'
            checked_output_path(target,root=Path(folder))
            write_new_json(target,{'first':True})
            with self.assertRaises(FileExistsError):write_new_json(target,{'second':True})
            self.assertEqual(json.loads(target.read_text()),{'first':True})

    def test_delivery_checksum_accepts_git_lf_and_windows_crlf(self):
        import hashlib
        from submission.project import verify_checksum_file
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'file.py';p.write_bytes(b'line1\r\nline2\r\n')
            h=hashlib.sha256(b'line1\nline2\n').hexdigest()
            manifest=root/'SHA256SUMS.txt';manifest.write_text(h+'  file.py\n')
            self.assertEqual(verify_checksum_file(manifest)['files'],1)
            p.write_bytes(b'changed\n')
            with self.assertRaises(ValueError):verify_checksum_file(manifest)


if __name__=='__main__':unittest.main()
