import json
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from src.training_profiles import PROFILES, content_hash, profile, verify_version
from src.batch_safety import assert_batch_state, attach_batch_guard
from src.run_phase5_experiment import _assert_experiment_configs_shared

ROOT = Path(__file__).resolve().parents[1]


class TrainingProfileTests(unittest.TestCase):
    def test_smoke_names_are_safe_on_both_windows_and_linux(self):
        from src.run_gpu_smoke import smoke_output
        with tempfile.TemporaryDirectory() as directory, patch('src.run_gpu_smoke.ROOT',Path(directory)):
            self.assertEqual(smoke_output('b1_r2_batch8').name,'b1_r2_batch8')
            for name in ('../outside','a/b','a\\b','CON','con.txt','LPT1','COM9','trailing.','bad:name',''):
                with self.assertRaises(ValueError,msg=name):
                    smoke_output(name)

    def test_smoke_audit_must_match_batch_dataset_and_cuda(self):
        from src.run_gpu_smoke import validate_batch_audit
        audit={'status':'prospective_loader_only','cuda_available':True,'batch_size':8,'dataset_version_id':'v2'}
        validate_batch_audit(audit,8,'v2')
        for changed in (dict(audit,batch_size=16),dict(audit,dataset_version_id='old'),dict(audit,cuda_available=False)):
            with self.assertRaises(ValueError):
                validate_batch_audit(changed,8,'v2')

    def test_smoke_check_never_calls_training(self):
        from src.run_gpu_smoke import main
        args=['--runtime-dir','unused','--batch-size','8','--name','test','--check']
        with patch('src.run_gpu_smoke.inspect_smoke',return_value={'would_train':False}) as inspect, \
             patch('src.run_gpu_smoke.run_smoke') as run, contextlib.redirect_stdout(io.StringIO()):
            main(args)
            inspect.assert_called_once()
            run.assert_not_called()

    def test_smoke_requires_an_explicit_mode(self):
        from src.run_gpu_smoke import main
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(['--runtime-dir','unused','--batch-size','8','--name','test'])
        self.assertEqual(error.exception.code,2)

    def test_smoke_passes_one_epoch_to_same_trainer_without_changing_recipe(self):
        from src.run_gpu_smoke import run_smoke
        from src.moral.trainer import MoralDetectionTrainer
        from src.training_lifecycle import MoralTrainingOnlyTrainer
        from unittest.mock import Mock
        common=yaml.safe_load((ROOT/'configs/phase8/common.yaml').read_text())
        experiment=yaml.safe_load((ROOT/'configs/phase8/E7.yaml').read_text())
        fake=Mock()
        fake.train.side_effect=RuntimeError('unit test stops before any training')
        inputs=(ROOT/'results/phase8_smoke/test',{'teacher':'fake.pt','version_id':'fixture'},experiment,common)
        with patch('src.run_gpu_smoke.smoke_inputs',return_value=inputs), \
             patch('ultralytics.YOLO',return_value=fake), patch('src.batch_safety.attach_batch_guard'):
            with self.assertRaisesRegex(RuntimeError,'unit test stops'):
                run_smoke(Path('unused'),8,'0','test')
        passed=fake.train.call_args.kwargs
        self.assertEqual(passed['epochs'],1)
        self.assertIs(passed['trainer'],MoralTrainingOnlyTrainer)
        self.assertTrue(issubclass(passed['trainer'],MoralDetectionTrainer))
        self.assertEqual(passed['moral_weight_mode'],'combined')
        self.assertFalse(passed['val'])
        self.assertEqual(passed['patience'],0)
        self.assertEqual(common['epochs'],150)

    def test_allowlist_matches_metadata_and_excludes_local_data(self):
        from src.prepare_github_export import ALLOWLIST, EXTENDED_ALLOWLIST
        expected = set(ALLOWLIST + EXTENDED_ALLOWLIST)
        actual = set(json.loads((ROOT/'EXPORT_ALLOWLIST.json').read_text())['files'])
        self.assertEqual(actual, expected)
        self.assertNotIn('config.yaml', expected)
        self.assertFalse(any(p.startswith(('manifests/', 'results/', 'datasets/')) for p in expected))
        self.assertFalse(any(Path(p).suffix in {'.pt','.zip','.jpg','.png','.csv'} for p in expected))

    def test_published_configs_do_not_depend_on_investigator_paths(self):
        for folder in ('phase5','phase8'):
            for path in (ROOT/'configs'/folder).glob('*.yaml'):
                values = yaml.safe_load(path.read_text())
                checkpoint = values.get('initialization', values.get('model'))
                if isinstance(checkpoint, dict):
                    checkpoint = checkpoint['checkpoint']
                self.assertFalse(Path(checkpoint).is_absolute(), str(path))
                if 'output_root' in values:
                    self.assertFalse(Path(values['output_root']).is_absolute())

    def test_reexport_is_sanitized_and_can_export_itself_again(self):
        from src.prepare_github_export import export_directory, _portable_text, PRIVATE_ROOTS
        self.assertNotIn(PRIVATE_ROOTS[0], _portable_text(PRIVATE_ROOTS[0]+'/private/image.jpg'))
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory)/'first', Path(directory)/'second'
            export_directory(first,copy=True,dataset_version='B1-r2',experiment_group='E5-E6-E7')
            result = subprocess.run([sys.executable,'-B','-m','src.prepare_github_export','--copy',
                '--dataset-version','B1-r2','--experiment-group','E5-E6-E7','--destination',str(second)],
                cwd=first,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads((first/'EXPORT_ALLOWLIST.json').read_text()),
                             json.loads((second/'EXPORT_ALLOWLIST.json').read_text()))
            self.assertFalse((second/'config.yaml').exists())
            self.assertFalse((second/'manifests').exists())
            self.assertFalse((second/'.git').exists())
            self.assertIn('Path.home()', (second/'src/prepare_github_export.py').read_text())

    def test_b0_counts_remain_unchanged_and_groups_cannot_cross(self):
        self.assertEqual(profile()['detections'], 6878)
        self.assertEqual(profile('B1-r2')['detections'], 7055)
        self.assertEqual(profile('B1-r2')['classes'], {'stand':6753, 'lying_down':302})
        with self.assertRaises(ValueError):
            profile('B1-r1')
        with self.assertRaises(ValueError):
            profile('B1-r2','E1-E3-E4')

    def test_semantic_digest_survives_path_remapping_but_not_score_mutation(self):
        images = [{'image_id':'one','image_sha256':'abc','split':'legacy_train','source_image':'/old/x.jpg'}]
        dets = [{'image_id':'one','detection_id':'one:det00000','teacher_confidence':'.7'}]
        self.assertEqual(content_hash(images,dets), content_hash([dict(images[0],source_image='/new/x.jpg')],dets))
        self.assertNotEqual(content_hash(images,dets), content_hash(images,[dict(dets[0],teacher_confidence='.8')]))

    def test_frozen_version_rejects_changed_target_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'configs/datasets').mkdir(parents=True)
            images = [{'image_id':'one'}]; detections = [{'detection_id':'one:det00000'}]
            (root/'configs/datasets/b1_r2_version.json').write_text(json.dumps({
                'dataset_version':'B1-r2','content_sha256':content_hash(images,detections)}))
            verify_version(root,images,detections,'B1-r2')
            with self.assertRaises(ValueError):
                verify_version(root,images,[dict(detections[0],class_id='1')],'B1-r2')

    def test_new_configs_share_conditions_and_match_old_training_recipe(self):
        _assert_experiment_configs_shared(ROOT/'configs/phase8', ('E5','E6','E7'))
        old = yaml.safe_load((ROOT/'configs/phase5/common.yaml').read_text())
        new = yaml.safe_load((ROOT/'configs/phase8/common.yaml').read_text())
        for key in ('initialization','seed','deterministic','image_size','epochs','patience','workers',
                    'optimizer','pretrained','val','validation_during_fit','augmentations','loss',
                    'optimizer_hyperparameters','moral'):
            self.assertEqual(old[key],new[key],key)

    def test_evaluation_adds_new_runs_without_replacing_old_defaults(self):
        from src.evaluate_preliminary import default_models
        self.assertEqual([r[0] for r in default_models()], ['E0','E1-150','E3-150','E4-95'])
        new=default_models('B1-r2')
        self.assertEqual([r[0] for r in new],['E5-150','E6-150','E7-150'])
        self.assertTrue(all(r[1]==150 and r[2].name=='last.pt' for r in new))

    def test_batch_guard_detects_silent_reduction_and_accepts_partial_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            callbacks = {}
            model = SimpleNamespace(add_callback=lambda event, fn: callbacks.__setitem__(event, fn))
            hooks = []
            internal = SimpleNamespace(register_forward_pre_hook=lambda fn: hooks.append(fn) or SimpleNamespace(remove=lambda:None))
            trainer = SimpleNamespace(args=SimpleNamespace(batch=8,nbs=64), batch_size=8,
                train_loader=SimpleNamespace(batch_size=8,dataset=list(range(9))), device='cuda:0',world_size=1,
                model=internal, save_dir=directory, epoch=0, accumulate=1)
            attach_batch_guard(model,8,'test-version')
            callbacks['on_pretrain_routine_end'](trainer)
            for n in (8,1):
                hooks[0](None,({'img':SimpleNamespace(shape=(n,3,640,640),device='cuda:0')},))
            callbacks['on_train_epoch_end'](trainer)
            callbacks['on_train_end'](trainer)
            record = json.loads((Path(directory)/'batch_evidence.json').read_text())
            self.assertEqual(record['epochs']['0']['images'],9)
            self.assertEqual(record['status'],'completed')
            trainer.batch_size = 4
            with self.assertRaises(ValueError):
                callbacks['on_train_batch_start'](trainer)
            self.assertEqual(json.loads((Path(directory)/'batch_evidence.json').read_text())['status'],'aborted_batch_changed')

    def test_cpu_is_not_silently_accepted_as_gpu_batch_evidence(self):
        trainer = SimpleNamespace(args=SimpleNamespace(batch=8),batch_size=8,
                                 train_loader=SimpleNamespace(batch_size=8),device='cpu',world_size=1)
        with self.assertRaises(ValueError):
            assert_batch_state(trainer,8)

    def test_new_runtime_with_tiny_extracted_fixture_no_zip_or_training(self):
        from test_prepare_training_runtime import PrepareTrainingRuntimeTests, digest
        from src.prepare_training_runtime import prepare_runtime
        fixture = PrepareTrainingRuntimeTests()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); project=root/'project'; bundle=root/'bundle'
            project.mkdir()
            fixture._make_project(project)
            shutil = __import__('shutil')
            shutil.copytree(ROOT/'configs/phase8',project/'configs/phase8')
            teacher_hash=fixture._make_bundle(bundle)
            from src.audit_utils import read_csv
            images=read_csv(bundle/'pseudolabels/images.csv')
            dets=read_csv(bundle/'pseudolabels/pseudo_labels_audit.csv')
            version={'dataset_version':'B1-r2','version_id':'fixture-v2','content_sha256':content_hash(images,dets)}
            (project/'configs/datasets').mkdir()
            (project/'configs/datasets/b1_r2_version.json').write_text(json.dumps(version))
            (bundle/'dataset_version.json').write_text(json.dumps(version))
            manifest=json.loads((bundle/'integrity_manifest.json').read_text())
            manifest.update(dataset_version='B1-r2',experiment_group='E5-E6-E7',version_id='fixture-v2')
            p=bundle/'dataset_version.json'
            manifest['files'].append({'path':p.name,'size_bytes':p.stat().st_size,'sha256':digest(p)})
            (bundle/'integrity_manifest.json').write_text(json.dumps(manifest))
            with patch('src.prepare_training_bundle.TEACHER_SHA256',teacher_hash):
                with self.assertRaisesRegex(ValueError,'versión solicitada'):
                    prepare_runtime(project,bundle,check_only=True)
            selected=dict(PROFILES['B1-r2'],images=3,detections=3,classes={'stand':2,'lying_down':1})
            with patch.dict(PROFILES,{'B1-r2':selected}), patch('src.prepare_training_bundle.TEACHER_SHA256',teacher_hash), \
                 patch('src.prepare_training_runtime.EXPECTED_IMAGE_COUNT',3):
                result=prepare_runtime(project,bundle,batch_size=2,dataset_version='B1-r2',experiment_group='E5-E6-E7')
            runtime=Path(result['runtime_root'])
            lock=json.loads((runtime/'experiment_lock.json').read_text())
            self.assertEqual(lock['experiments'],['E5','E6','E7'])
            self.assertEqual(lock['version_id'],'fixture-v2')
            self.assertFalse((project/'results/phase5_runtime').exists())
            self.assertTrue((runtime/'configs/phase5/E5.yaml').exists())


if __name__ == '__main__':
    unittest.main()
