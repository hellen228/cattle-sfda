import json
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
