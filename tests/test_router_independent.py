"""CPU unittest coverage using the locally pinned baseline (no downloads).

Run: Python -m unittest discover -s tests -p test_router_independent.py -v
Requires torch, numpy, tqdm and filelock. Torchvision/PIL/CUDA are only needed
for the real extraction/online stages, not these deterministic CPU checks.
"""
import ast
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'cc60b773698c4d95705acb7632256f105105967a'


class IndependentRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.baseline = tempfile.TemporaryDirectory(prefix='independent-baseline-')
        data = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT),
                                        'archive', REVISION, 'internvl_router', 'internvl_router_reg', 'internvl_benchmark'])
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(cls.baseline.name, filter='data')
        sys.path.insert(0, cls.baseline.name)
        sys.path.insert(0, str(ROOT))

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(ROOT))
        sys.path.remove(cls.baseline.name)
        cls.baseline.cleanup()

    def make_data(self, root):
        from internvl_benchmark.store import atomic_json, digest, identity
        from internvl_router.data import save_dataset
        from internvl_router_independent.features import PREPROCESS, FEATURE_SCHEMA
        from internvl_benchmark.cache import CAMERAS
        root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(19)
        n, frames = 18, 6
        lens = np.tile([3, 4, 5], 6)
        a = dict(frame_row=np.repeat(np.arange(frames), 3), split=np.repeat(np.arange(frames)%3, 3),
                 q_offsets=np.r_[0, np.cumsum(lens)], q_tokens=np.arange(lens.sum())%7,
                 question_id=np.arange(n)%3, template_id=np.arange(n)%2,
                 prompt_length=np.arange(n)*13+1600,
                 delta=rng.uniform(.001, .08, (n, 7))+np.linspace(.7, .01, 7))
        save_dataset(root, a, rng.normal(size=(7, 2048)), np.arange(7), dict(cells=16, max_question=119))
        np.save(root/'pooled.npy', rng.normal(size=(frames, 6, 16, 2048)).astype('float16'))
        layout = dict(pool=4, frame_keys=[f'frame-{i}' for i in range(frames)], source_index=list(range(frames)),
                      source_fingerprint='synthetic')
        atomic_json(root/'pooled.json', dict(identity=layout, complete=True,
                    frame_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in np.load(root/'pooled.npy')]))
        np.save(root/'efficientnet_global.npy', rng.normal(size=(frames, 6, 1280)).astype('float16'))
        np.save(root/'efficientnet_spatial.npy', rng.normal(size=(frames, 6, 16, 1280)).astype('float16'))
        spec = dict(schema=FEATURE_SCHEMA, frame_keys=layout['frame_keys'], camera_order=list(CAMERAS),
                    dataset=digest(root/'manifest.json'), preprocessing=PREPROCESS,
                    weights='EfficientNet_B0_Weights.IMAGENET1K_V1', spatial_order='camera,row,column,channel')
        files = {n: digest(root/n) for n in ('efficientnet_global.npy', 'efficientnet_spatial.npy')}
        atomic_json(root/'efficientnet.json', dict(identity=spec, files=files, complete=True,
                    fingerprint=identity(dict(identity=spec, files=files))))
        return a

    def test_all_shapes_counts_masks_and_gradients(self):
        from internvl_router_independent import VARIANTS
        from internvl_router_independent.preflight import check, EXPECTED
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_data(root)
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    result = check(root, variant, 'cpu')
                    self.assertEqual(result['parameters'], EXPECTED[variant])
                    self.assertTrue(result['finite_forward_backward'])
                    self.assertTrue(result['padding_invariance'])

    def test_baselines_are_exact_crb_classes_and_state_dicts(self):
        from internvl_router_crb.model import TextRouter
        from internvl_router_reg.model import CurveRouter
        from internvl_router_independent.model import make_model
        q, mask = torch.randn(2, 3, 2048), torch.ones(2, 3, dtype=torch.bool)
        for variant, original in [('E0', TextRouter(119)), ('E1', CurveRouter(cells=16, max_question=119))]:
            candidate = make_model(variant)
            self.assertIs(type(candidate), type(original))
            candidate.load_state_dict(original.state_dict(), strict=True)
            v = None if variant == 'E0' else torch.randn(2, 6, 16, 2048)
            original.eval(); candidate.eval()
            with torch.no_grad():
                torch.testing.assert_close(original(v, q, mask), candidate(v, q, mask), atol=0, rtol=0)

    def test_bottleneck_single_ln_global_no_cell_and_config_validation(self):
        from internvl_router_independent.config import Config
        from internvl_router_independent.model import make_model
        global_ = make_model('E3a')
        self.assertFalse(hasattr(global_, 'cell'))
        self.assertIsInstance(global_.question_norm, torch.nn.LayerNorm)
        self.assertFalse(any(isinstance(m, torch.nn.LayerNorm) for m in global_.question_proj.modules()))
        self.assertEqual(global_.question_proj[0].in_features, 2048)
        self.assertEqual(global_.question_proj[0].out_features, 64)
        with self.assertRaises(ValueError):
            Config(visual_encoder='vlm', visual_pooling='global')
        with self.assertRaises(ValueError):
            Config(visual_encoder='efficientnet_b0', freeze_visual_encoder=False)
        with self.assertRaises(ValueError):
            global_(torch.zeros(2, 6, 16, 1280), torch.zeros(2, 3, 2048), torch.ones(2, 3, dtype=torch.bool))

    def test_pool_layout_and_global_uses_original_seven_grid(self):
        from internvl_router_independent.features import pool_features
        maps = torch.arange(1280*49, dtype=torch.float32).reshape(1, 1280, 7, 7).square()
        global_, spatial = pool_features(maps)
        torch.testing.assert_close(global_, maps.mean((-2,-1)))
        expected = torch.nn.functional.adaptive_avg_pool2d(maps, (4,4))
        torch.testing.assert_close(spatial[:, 5], expected[:, :, 1, 1])
        self.assertFalse(torch.allclose(global_, spatial.mean(1)))

    def test_frozen_encoder_stays_in_eval(self):
        from internvl_router_independent.features import FrozenEfficientNet
        model = FrozenEfficientNet.__new__(FrozenEfficientNet)
        torch.nn.Module.__init__(model)
        model.features = torch.nn.Sequential(torch.nn.BatchNorm2d(3), torch.nn.Dropout(.5))
        model.requires_grad_(False)
        model.train()
        before = model.features[0].running_mean.clone()
        with torch.inference_mode():
            model(torch.randn(2, 3, 7, 7))
        self.assertFalse(any(m.training for m in model.modules()))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        torch.testing.assert_close(before, model.features[0].running_mean)

    def test_cache_mapping_zero_and_whole_frame_shuffle(self):
        from internvl_router_independent.data import Inputs
        from internvl_router_independent.features import validate_features
        from internvl_benchmark.store import atomic_json, read_json
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_data(root)
            data = Inputs(root, 'E2b', 'cpu')
            rows, donor = np.array([0,3]), np.array([9,12])
            v, q, mask = data.batch(rows, visual_rows=donor)
            expected = np.load(root/'efficientnet_spatial.npy')[data.a['frame_row'][donor]]
            np.testing.assert_array_equal(v.numpy(), expected)
            zero, q0, mask0 = data.batch(rows, zero_visual=True)
            self.assertEqual(zero.shape, v.shape)
            self.assertEqual(torch.count_nonzero(zero).item(), 0)
            torch.testing.assert_close(q0, q)
            torch.testing.assert_close(mask0, mask)
            layout = read_json(root/'pooled.json')
            layout['identity']['frame_keys'].reverse()
            atomic_json(root/'pooled.json', layout)
            with self.assertRaisesRegex(ValueError, 'mapping'):
                validate_features(root)
            del data  # release Windows memmap before TemporaryDirectory cleanup

    def test_matched_donors_never_same_frame(self):
        from internvl_router_independent.diagnostics import matched_donors
        frames = np.array([0,0,0,1,2,3,3])
        groups = np.array([0,0,0,0,0,1,1])
        ix, donor = matched_donors(groups, frames, 42)
        self.assertEqual(len(ix), 4)
        self.assertTrue(np.all(frames[ix] != frames[donor]))
        self.assertTrue(np.all(groups[ix] == groups[donor]))
        np.testing.assert_array_equal(np.sort(ix), np.sort(donor))

    def test_extraction_resume_commits_each_frame_and_detects_payload_corruption(self):
        from internvl_benchmark.cache import CAMERAS, frame_key
        from internvl_benchmark.store import atomic_json, read_json
        from internvl_router_independent import features
        class FakeImage:
            def __init__(self, path):
                self.value = float(Path(path).read_text())
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def convert(self, mode):
                return self

        class Encoder(torch.nn.Module):
            calls = 0
            fail_at = 3
            def __init__(self):
                super().__init__()
                self.provenance = dict(weights='EfficientNet_B0_Weights.IMAGENET1K_V1',
                    torchvision='synthetic', torch='synthetic', preprocessing=features.PREPROCESS)
                self.transform = lambda image: torch.full((3,224,224), image.value)
            def forward(self, images):
                Encoder.calls += 1
                if Encoder.calls == Encoder.fail_at:
                    raise RuntimeError('simulated interruption')
                values = images[:,0,0,0]
                return values[:,None,None,None].expand(-1,1280,7,7)

        pil = types.ModuleType('PIL')
        pil.Image = types.SimpleNamespace(open=FakeImage)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            groups, image_paths, keys = {}, {}, []
            for frame in range(3):
                paths = [f'frame{frame}-{camera}.jpg' for camera in range(6)]
                key = frame_key(paths)
                keys.append(key)
                groups[key] = paths
                for camera, raw in enumerate(paths):
                    image_paths[raw] = root/raw
                    image_paths[raw].write_text(str(frame*10+camera))
            atomic_json(root/'manifest.json', dict(synthetic=True))
            atomic_json(root/'pooled.json', dict(identity=dict(frame_keys=keys)))
            with mock.patch.dict(sys.modules, {'PIL':pil}), mock.patch.object(features, 'FrozenEfficientNet', Encoder):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    features.extract(root, groups, image_paths, device='cpu', batch_frames=1)
                self.assertEqual(len(read_json(root/'efficientnet_progress.json')['frame_hashes']), 1)
                Encoder.calls, Encoder.fail_at = 0, -1
                features.extract(root, groups, image_paths, device='cpu', batch_frames=1)
                self.assertEqual(Encoder.calls, 3)  # synthetic warmup plus ONLY two uncommitted frames
                self.assertTrue(read_json(root/'efficientnet.json')['complete'])
                actual = np.load(root/'efficientnet_global.npy')
                np.testing.assert_array_equal(actual[:,:,0], np.arange(6)[None]+np.arange(3)[:,None]*10)
                spatial = np.load(root/'efficientnet_spatial.npy')
                np.testing.assert_array_equal(spatial[:,:,:,0], np.repeat(actual[:,:,0,None], 16, axis=2))
                features.extract(root, groups, image_paths, device='cpu', batch_frames=1)
                self.assertEqual(Encoder.calls, 3)  # completed cache never reruns the encoder
                with (root/'efficientnet_global.npy').open('r+b') as stream:
                    stream.seek(-2,2)
                    stream.write(b'\x00\x00')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    features.validate_features(root)

    def test_ten_epoch_training_calibrates_only_validation_and_freezes_test(self):
        from internvl_benchmark.store import atomic_json, digest, read_json
        from internvl_router_reg.policy import calibrate_lambda, cost_matrix, choose
        from internvl_router_independent import training
        from internvl_router_independent.runner import source_identity
        self.assertEqual(training.RECIPE10['epochs'], 10)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output = root/'cache', root/'trained'
            a = self.make_data(cache/'train')
            self.make_data(cache/'official')
            output.mkdir()
            atomic_json(cache/'independent_cache.json', dict(fingerprint='synthetic-cache'))
            atomic_json(output/'version.json', dict(mode='train', code=source_identity()))
            atomic_json(output/'inputs_meta.json', dict(synthetic=True))
            atomic_json(output/'settings.json', dict(target_mean_k=64., budget_targets=[32.,64.,128.],
                        cache_fingerprint='synthetic-cache'))
            val = np.flatnonzero(a['split'] == 1)
            expected_cost = cost_matrix(a['prompt_length'][val])
            calls = []

            def validation_only(pred, cost, target):
                np.testing.assert_array_equal(cost, expected_cost)
                calls.append(target)
                return calibrate_lambda(pred, cost, target)

            with mock.patch.object(training, 'calibrate_lambda', side_effect=validation_only), redirect_stdout(io.StringIO()):
                training.fit(cache, output, 'E2a', 'cpu')
            self.assertEqual(len(calls), 13)  # ten epochs + three operating points
            self.assertEqual(read_json(output/'E2a/offline.json')['meta']['identity']['recipe']['epochs'], 10)
            before = digest(output/'E2a/calibration.json')
            with mock.patch.object(training, 'calibrate_lambda', side_effect=AssertionError('test recalibration forbidden')), redirect_stdout(io.StringIO()):
                selected = training.route(cache, output, root/'official', 'E2a', 64, 'cpu')
            self.assertEqual(before, digest(output/'E2a/calibration.json'))
            with np.load(root/'official/E2a/predictions.npz') as pack:
                _, point = training.load_calibration(output, 'E2a', 64)
                expected = choose(pack['d_hat'], cost_matrix(a['prompt_length']), point['lam'])
                np.testing.assert_array_equal(selected, expected)
            for _ in range(2):
                training.load_best(output, 'E2a', 'cpu')
            calibration = read_json(output/'E2a/calibration.json')
            calibration['checkpoint_sha'] = 'wrong-checkpoint'
            atomic_json(output/'E2a/calibration.json', calibration)
            with self.assertRaisesRegex(ValueError, 'calibration'):
                training.load_calibration(output, 'E2a', 64)

    def test_cost_formula_matches_e1_and_accounts_for_bottleneck(self):
        from internvl_router_independent.metrics import router_cost
        length = np.array([1,50,119])
        n = length+97
        expected = (2*(length+96)*2048*256 + 2*(8*n*256**2+4*n*n*256+4*n*256*512)
                    +2*(256*64+64*7))
        np.testing.assert_array_equal(router_cost('E1', length), expected)
        self.assertTrue(np.all(router_cost('E2a', length) < router_cost('E2b', length)))
        self.assertTrue(np.all(router_cost('E3b', length) < router_cost('E2b', length)))

    def test_official_resume_rejects_changed_budget_before_routing(self):
        from internvl_benchmark.store import atomic_json, digest
        from internvl_router_independent.runner import prepare_output
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, trained, output = root/'cache', root/'trained', root/'official'
            atomic_json(cache/'independent_cache.json', dict(fingerprint='feature-cache'))
            atomic_json(trained/'settings.json', dict(target_mean_k=64))
            atomic_json(trained/'version.json', dict(synthetic=True))
            prepare_output(output, ('E2a',), mode='test', cache=cache, trained=trained, target=64)
            before = digest(output/'test_settings.json')
            prepare_output(output, ('E2a','E2b'), mode='test', cache=cache, trained=trained, target=64)
            with self.assertRaisesRegex(ValueError, 'fresh test output'):
                prepare_output(output, ('E2a',), mode='test', cache=cache, trained=trained, target=32)
            self.assertEqual(before, digest(output/'test_settings.json'))

    def fake_image_hub(self):
        from internvl_benchmark.cache import CAMERAS
        from internvl_router_independent.images import IMAGE_REVISION
        frames = [[f'data/nuscenes/samples/{c}/frame.jpg' for c in CAMERAS]]
        contents = {p.removeprefix('data/'): ('image-'+str(i)).encode() for i,p in enumerate(frames[0])}
        siblings = [types.SimpleNamespace(rfilename=n, size=len(value),
                    lfs=dict(sha256=hashlib.sha256(value).hexdigest()), blob_id=None) for n,value in contents.items()]
        calls = dict(metadata=[], downloads=[])
        hub = types.ModuleType('huggingface_hub')
        class API:
            def __init__(self, token=None):
                self.token = token
            def repo_info(self, repo, **kwargs):
                calls['metadata'].append((repo, kwargs, self.token))
                return types.SimpleNamespace(sha=IMAGE_REVISION, siblings=siblings)
        def download(repo, name, **kwargs):
            calls['downloads'].append((name, kwargs))
            path = Path(kwargs['local_dir'])/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents[name])
            return str(path)
        hub.HfApi = API
        hub.hf_hub_download = download
        hub.get_token = lambda: 'synthetic-hf-token'
        return frames, contents, hub, calls

    def test_download_resume_skips_valid_files_reuses_old_and_repairs_corruption(self):
        from internvl_router_independent.images import resolve_images
        from internvl_benchmark.store import read_json
        frames, contents, hub, calls = self.fake_image_hub()
        names = sorted(contents)
        with tempfile.TemporaryDirectory() as temporary:
            root, old = Path(temporary)/'images', Path(temporary)/'old'
            for base,name,value in [(root,names[0],contents[names[0]]),
                                    (root,names[1],b'X'*len(contents[names[1]])),
                                    (old,names[2],contents[names[2]])]:
                (base/name).parent.mkdir(parents=True, exist_ok=True)
                (base/name).write_bytes(value)
            stream = io.StringIO()
            with mock.patch.dict(sys.modules, {'huggingface_hub':hub}), redirect_stdout(stream):
                result = resolve_images(frames, '', root, reuse_roots=(old,))
                self.assertEqual(len(calls['downloads']), 4)
                for raw,path in result.items():
                    self.assertEqual(path.read_bytes(), contents[raw.removeprefix('data/')])
                flags = {name: kw['force_download'] for name,kw in calls['downloads']}
                self.assertNotIn(names[0], flags)
                self.assertNotIn(names[2], flags)
                self.assertTrue(flags[names[1]])
                self.assertFalse(flags[names[3]])
                self.assertTrue(all(kw['token'] == 'synthetic-hf-token' for _,kw in calls['downloads']))
                self.assertNotIn('synthetic-hf-token', stream.getvalue())
                hub.HfApi = mock.Mock(side_effect=AssertionError('metadata network call on resume'))
                hub.hf_hub_download = mock.Mock(side_effect=AssertionError('redownload of valid images'))
                resolve_images(frames, '', root)
                # Mounting the old image tree in a new session reuses both its
                # metadata and payload, without any Hugging Face requests.
                fresh = Path(temporary)/'new-session'
                resolve_images(frames, '', fresh, reuse_roots=(root,))
                self.assertTrue(read_json(fresh/'image_progress.json')['complete'])
            self.assertTrue(read_json(root/'image_progress.json')['complete'])
            self.assertEqual(read_json(root/'image_progress.json')['verified'], 6)

    def test_retry_after_seconds_http_date_and_shared_cooldown(self):
        from datetime import datetime, timezone
        from internvl_router_independent.images import Cooldown, retry_after_seconds, _retry
        self.assertEqual(retry_after_seconds('45', 60), 45)
        self.assertEqual(retry_after_seconds('invalid', 120), 120)
        self.assertEqual(retry_after_seconds('nan', 60), 60)
        self.assertEqual(retry_after_seconds('Thu, 01 Jan 2026 00:00:45 GMT', 60,
                         datetime(2026,1,1,tzinfo=timezone.utc)), 45)
        clock = [0.]
        class Stop:
            def is_set(self):
                return False
            def wait(self, seconds):
                clock[0] += seconds
        gate = Cooldown(Stop(), clock=lambda: clock[0])
        gate.defer(45)
        gate.defer(10)  # another worker cannot shorten the global deadline
        observed = []
        _retry(lambda: observed.append(clock[0]), gate, 1, 'peer worker')
        self.assertEqual(observed, [45.])

    def test_429_retries_metadata_and_file_requests_without_real_sleep(self):
        from internvl_router_independent import images
        frames, contents, hub, calls = self.fake_image_hub()
        gates = []
        class NoSleep(images.Cooldown):
            def __init__(self, stop):
                self.now = 0.
                super().__init__(stop, clock=lambda: self.now)
                gates.append(self)
            def wait(self):
                if self.stop.is_set():
                    raise RuntimeError('stopped')
                self.now = max(self.now, self.deadline)
        class Limited(Exception):
            def __init__(self):
                self.response = types.SimpleNamespace(status_code=429, headers={'Retry-After':'45'})
        api = hub.HfApi
        attempts = []
        class FlakyAPI(api):
            def repo_info(self, *args, **kwargs):
                attempts.append(gates[0].now)
                if len(attempts) == 1:
                    raise Limited()
                return super().repo_info(*args, **kwargs)
        original = hub.hf_hub_download
        file_attempts = []
        def flaky(*args, **kwargs):
            file_attempts.append(gates[0].now)
            if len(file_attempts) == 1:
                raise Limited()
            return original(*args, **kwargs)
        hub.HfApi, hub.hf_hub_download = FlakyAPI, flaky
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(sys.modules, {'huggingface_hub':hub}), \
                mock.patch.object(images, 'Cooldown', NoSleep), redirect_stdout(io.StringIO()):
            images.resolve_images(frames, '', Path(temporary), download_workers=1, max_retries=2)
        self.assertEqual(attempts, [0.,45.])
        self.assertEqual(file_attempts[:2], [45.,90.])
        self.assertEqual(len(calls['downloads']), 6)
        self.assertEqual(len(gates), 1)  # metadata and every worker use the same cooldown

    def test_retry_exhaustion_preserves_verified_files_and_next_run_continues(self):
        from internvl_router_independent import images
        frames, contents, hub, calls = self.fake_image_hub()
        names = sorted(contents)
        class NoSleep(images.Cooldown):
            def wait(self):
                if self.stop.is_set():
                    raise RuntimeError('stopped')
        class Limited(Exception):
            def __init__(self):
                self.response = types.SimpleNamespace(status_code=429, headers={'Retry-After':'45'})
        attempts = []
        original = hub.hf_hub_download
        def limited(repo, name, **kwargs):
            attempts.append(name)
            raise Limited()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/names[0]).parent.mkdir(parents=True)
            (root/names[0]).write_bytes(contents[names[0]])
            hub.hf_hub_download = limited
            with mock.patch.dict(sys.modules, {'huggingface_hub':hub}), mock.patch.object(images, 'Cooldown', NoSleep), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'same image directory'):
                    images.resolve_images(frames, '', root, download_workers=1, max_retries=1)
                self.assertEqual(len(attempts), 2)
                self.assertEqual((root/names[0]).read_bytes(), contents[names[0]])
                hub.hf_hub_download = original
                images.resolve_images(frames, '', root, download_workers=1)
            self.assertEqual(len(calls['downloads']), 5)
            self.assertNotIn(names[0], [name for name,_ in calls['downloads']])

    def test_three_notebooks_compile_embed_current_source_and_rebuild_identically(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        try:
            import build_router_independent_notebooks as builder
            paths = [ROOT/f'notebooks/kaggle_router_independent_{s}.ipynb' for s in ('cache','train','test')]
            before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
            builder.build()
            self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
            for path in paths:
                notebook = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(notebook['nbformat'], 4)
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        compile(''.join(cell['source']), cell['id'], 'exec')
                        self.assertEqual(cell['outputs'], [])
                        self.assertIsNone(cell['execution_count'])
                setup = ast.parse(''.join(notebook['cells'][1]['source']))
                encoded = next(ast.literal_eval(n.args[0]) for n in ast.walk(setup)
                               if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                               and n.func.attr == 'b64decode' and isinstance(n.args[0], ast.Constant))
                files = json.loads(zlib.decompress(base64.b64decode(encoded)))
                self.assertEqual(files, builder.package_files())
                self.assertEqual(files['router_kaggle.py'],
                                 (ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf-8'))
                for name, code in files.items():
                    compile(code, name, 'exec')
        finally:
            sys.path.remove(str(ROOT/'scripts'))

    def test_notebook_installs_and_imports_image_index_helper_from_its_bundle(self):
        # Execute the real install tail, without cloning, pip, Kaggle paths or
        # mocked router_kaggle imports. This catches missing files in the bundle.
        for stage in ('cache', 'train', 'test'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temporary:
                nb = json.loads((ROOT/f'notebooks/kaggle_router_independent_{stage}.ipynb').read_text(encoding='utf-8'))
                setup = ''.join(nb['cells'][1]['source'])
                install = ast.parse(setup[setup.rindex('import base64, zlib'):])
                nodes = []
                for node in install.body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'WORK' for t in node.targets):
                        break
                    nodes.append(node)
                source = Path(temporary)
                old_path = sys.path.copy()
                previous = sys.modules.pop('router_kaggle', None)
                calls = []

                def activate(directory, packages):
                    calls.append(packages)
                    sys.path.insert(0, str(directory))
                    sys.modules.pop('router_kaggle', None)

                scope = dict(SOURCE=source, Path=Path, json=json, activate_source=activate)
                try:
                    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<notebook-install>', 'exec'), scope)
                    module = scope['router_kaggle']
                    self.assertEqual(Path(module.__file__).resolve(), (source/'router_kaggle.py').resolve())
                    self.assertTrue(callable(module.read_subset))
                    self.assertIn('router_kaggle', calls[0])
                finally:
                    sys.path[:] = old_path
                    sys.modules.pop('router_kaggle', None)
                    if previous is not None:
                        sys.modules['router_kaggle'] = previous


if __name__ == '__main__':
    unittest.main()
