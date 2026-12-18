"""CPU tests for drivemm_cache: vendored code identity, the cut-tower feature, weights mapping, images, cache, notebooks."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from drivemm_cache import cache as store
from drivemm_cache import vendored
from drivemm_cache.encoder import VisionEncoder, read_vision_tensors, split_state
from drivemm_cache.images import load_frame, resolve_images
from drivemm_cache.sources import CHANNELS, VENDORED, read_frames, sha256

ROOT = Path(__file__).resolve().parents[1]
TINY = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, image_size=384, patch_size=14)  # 27x27 = 729 tokens, as the official assert requires
CONFIG = dict(mm_vision_tower='google/siglip-so400m-patch14-384', mm_projector_type='mlp2x_gelu', mm_hidden_size=32,
              hidden_size=16)


def tiny_checkpoint(seed=0):
    """A full (uncut) tiny SigLIP + projector and the checkpoint tensors DriveMM would store for them."""
    siglip, builder = vendored.load()
    torch.manual_seed(seed)
    full = siglip.SigLipVisionModel(siglip.SigLipVisionConfig(**TINY)).eval()
    for p in full.parameters():
        torch.nn.init.normal_(p, std=0.2)
    projector = builder.build_vision_projector(type('C', (), CONFIG)).eval()
    tensors = {}
    for k, v in full.state_dict().items():
        if '.layers.2.' in k or k.startswith('vision_model.head.'):
            continue  # DriveMM's checkpoint has no last layer and no head
        tensors['model.vision_tower.vision_tower.' + k] = v.clone()
    for k, v in projector.state_dict().items():
        tensors['model.mm_projector.' + k] = v.clone()
    return full, projector, tensors


def tiny_encoder(tensors):
    siglip, _ = vendored.load()
    encoder = VisionEncoder(CONFIG, tensors, device='cpu', dtype=torch.float32,
                            vision_config=siglip.SigLipVisionConfig(**TINY))
    return encoder


def images(count=6, seed=0):
    from PIL import Image
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (20, 36, 3), dtype=np.uint8)) for _ in range(count)]


def test_vendored_files_are_the_official_bytes_and_load_without_llava():
    for name, (_, digest) in VENDORED.items():
        assert sha256(ROOT / 'drivemm_cache/vendor' / name) == digest
    import importlib.util
    sys.modules.pop('llava', None)
    sys.modules.pop('llava.utils', None)
    official_installed = importlib.util.find_spec('llava') is not None  # the parity notebook installs it
    siglip, builder = vendored.load()
    assert hasattr(siglip, 'SigLipVisionTower') and hasattr(builder, 'build_vision_projector')
    if not official_installed:  # the temporary llava.utils stub must not be left behind
        assert 'llava' not in sys.modules and 'llava.utils' not in sys.modules


def test_vendored_default_config_is_siglip_so400m_384():
    siglip, _ = vendored.load()
    c = siglip.SigLipVisionConfig()
    assert (c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.image_size, c.patch_size) == \
        (1152, 4304, 27, 16, 384, 14)
    assert c.hidden_act == 'gelu_pytorch_tanh' and c.layer_norm_eps == 1e-6
    p = siglip.SigLipImageProcessor()
    assert tuple(p.size) == (384, 384) and tuple(p.image_mean) == (0.5,) * 3 and tuple(p.image_std) == (0.5,) * 3


def test_cut_tower_feature_is_the_penultimate_layer_of_the_full_tower_then_projector():
    full, projector, tensors = tiny_checkpoint()
    encoder = tiny_encoder(tensors)
    assert len(encoder.tower.vision_tower.vision_model.encoder.layers) == 2
    pixels = encoder.preprocess(images())
    assert tuple(pixels.shape) == (6, 3, 384, 384)
    got = encoder.encode(pixels)
    with torch.no_grad():
        penultimate = full(pixels, output_hidden_states=True).hidden_states[-2]
        expected = projector(penultimate)
    assert got.shape == (6, 729, 16)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_encode_frame_returns_finite_fp16_one_forward_for_six_images():
    _, _, tensors = tiny_checkpoint()
    encoder = tiny_encoder(tensors)
    out = encoder.encode_frame(images())
    assert out.dtype == np.float16 and out.shape == (6, 729, 16) and np.isfinite(out).all()


def test_weights_must_match_exactly():
    _, _, tensors = tiny_checkpoint()
    with pytest.raises(ValueError, match='Unexpected checkpoint tensor'):
        split_state({**tensors, 'model.image_newline': torch.zeros(16)})
    missing = dict(tensors)
    missing.pop(next(k for k in missing if '.layers.1.' in k))
    with pytest.raises(RuntimeError, match='Missing key'):
        tiny_encoder(missing)


def test_read_vision_tensors_takes_only_indexed_vision_keys_from_one_shard(tmp_path):
    from safetensors.torch import save_file
    _, _, tensors = tiny_checkpoint()
    shard = tmp_path / 'model-00004-of-00004.safetensors'
    save_file({**tensors, 'lm_head.weight': torch.zeros(2, 2)}, str(shard))
    weight_map = {k: shard.name for k in tensors} | {'lm_head.weight': shard.name, 'model.image_newline': 'model-00001.safetensors'}
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(weight_map=weight_map)))
    got = read_vision_tensors(index, shard)
    assert set(got) == set(tensors)
    weight_map[next(iter(tensors))] = 'model-00003.safetensors'
    index.write_text(json.dumps(dict(weight_map=weight_map)))
    with pytest.raises(ValueError, match='not all in'):
        read_vision_tensors(index, shard)


def frame_paths(i):
    return [f'data/nuscenes/samples/{c}/scene{i}__{c}__{i}.jpg' for c in CHANNELS.values()]


def write_images(root, frames):
    from PIL import Image
    for frame in frames:
        for raw in frame:
            path = root / raw[5:]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (36, 20), (len(raw) % 255, 10, 20)).save(path)


def test_read_frames_checks_camera_channels(tmp_path):
    rows = [dict(camera_paths=dict(zip(CHANNELS, frame_paths(i % 2)))) for i in range(3)]
    path = tmp_path / 'test.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    frames = read_frames(path, expected_frames=2, expected_questions=3)
    assert frames == [frame_paths(0), frame_paths(1)]
    swapped = dict(zip(CHANNELS, frame_paths(0)))
    swapped['Front'], swapped['Back'] = swapped['Back'], swapped['Front']
    path.write_text(json.dumps(dict(camera_paths=swapped)) + '\n')
    with pytest.raises(ValueError, match='does not name CAM_FRONT'):
        read_frames(path, expected_frames=None, expected_questions=None)


def test_images_resolve_by_path_or_unique_name_and_never_download(tmp_path):
    frames = [frame_paths(0), frame_paths(1)]
    write_images(tmp_path / 'a', frames[:1])
    flat = tmp_path / 'a' / 'flat'
    flat.mkdir()
    from PIL import Image
    for raw in frames[1]:
        Image.new('RGB', (36, 20)).save(flat / Path(raw).name)
    resolved = resolve_images(frames, tmp_path / 'a')
    assert len(resolved) == 12 and all(p.is_file() for p in resolved.values())
    assert len(load_frame(frames[0], resolved)) == 6
    with pytest.raises(FileNotFoundError, match='missing'):
        resolve_images(frames + [frame_paths(9)], tmp_path / 'a')
    Image.new('RGB', (4, 4)).save(tmp_path / 'a' / Path(frames[1][0]).name)
    with pytest.raises(ValueError, match='Ambiguous'):
        resolve_images(frames, tmp_path / 'a')
    with pytest.raises(ValueError, match='IMAGE_INPUT is required'):
        resolve_images(frames, '')


def make_run(tmp_path, frames=3, geometry=(6, 729, 16)):
    return store.initialize(tmp_path / 'run', [frame_paths(i) for i in range(frames)], geometry=geometry,
                            model=dict(id='m'), sources=dict(s=1), images=dict(sha256={}), pipeline=dict(p=1))


def values(rows, geometry=(6, 729, 16), seed=0):
    return np.random.default_rng(seed).standard_normal((len(rows), *geometry)).astype(np.float16)


def test_cache_commit_resume_finalize_validate_and_read(tmp_path):
    path = make_run(tmp_path)
    assert make_run(tmp_path) == path  # same identity reopens
    store.commit(path, [0, 2], values([0, 2]), worker=0)
    assert set(store.committed(path)) == {0, 2}
    with pytest.raises(ValueError, match='Incomplete'):
        store.finalize(path, runtime={})
    store.commit(path, [1], values([1], seed=1), worker=1)
    manifest = store.finalize(path, runtime=dict(gpu='cpu'))
    assert manifest['complete'] and manifest['shape'] == [3, 6, 729, 16] and len(manifest['frame_sha256']) == 3
    reader = store.CacheReader(tmp_path / 'run')
    np.testing.assert_array_equal(reader[frame_paths(1)], values([1], seed=1)[0])
    assert reader.row(frame_paths(2)) == 2


def test_cache_refuses_other_identity_bad_values_and_detects_tampering(tmp_path):
    path = make_run(tmp_path)
    with pytest.raises(ValueError, match='different identity'):
        store.initialize(tmp_path / 'run', [frame_paths(i) for i in range(3)], geometry=(6, 729, 16), model=dict(id='other'),
                         sources=dict(s=1), images=dict(sha256={}), pipeline=dict(p=1))
    (tmp_path / 'other').mkdir()
    (tmp_path / 'other' / 'x').write_text('x')
    with pytest.raises(ValueError, match='not empty'):
        store.initialize(tmp_path / 'other', [frame_paths(0)], geometry=(6, 729, 16), model={}, sources={}, images={}, pipeline={})
    with pytest.raises(ValueError, match='fp16'):
        store.commit(path, [0], values([0]).astype(np.float32), worker=0)
    bad = values([0])
    bad[0, 0, 0, 0] = np.inf
    with pytest.raises(FloatingPointError):
        store.commit(path, [0], bad, worker=0)
    store.commit(path, [0], values([0]), worker=0)
    with pytest.raises(ValueError, match='already exists'):
        store.commit(path, [0], values([0]), worker=0)
    array = np.load(tmp_path / 'run' / store.FEATURES, mmap_mode='r+')
    array[0, 0, 0, 0] += 1
    array.flush()
    del array
    with pytest.raises(ValueError, match='does not match its receipt'):
        store.committed(path)


def test_finalized_cache_detects_changed_features(tmp_path):
    path = make_run(tmp_path, frames=1)
    store.commit(path, [0], values([0]), worker=0)
    store.finalize(path, runtime={})
    array = np.load(tmp_path / 'run' / store.FEATURES, mmap_mode='r+')
    array[0, 1, 1, 1] = 0
    array.flush()
    del array
    with pytest.raises(ValueError, match='checksum mismatch'):
        store.validate(tmp_path / 'run')


def test_worker_encodes_assigned_frames_and_resumes(tmp_path, monkeypatch):
    from internvl_benchmark.cache import _json
    from drivemm_cache import worker
    frames = [frame_paths(i) for i in range(3)]
    write_images(tmp_path / 'img', frames)
    resolved = resolve_images(frames, tmp_path / 'img')
    path = make_run(tmp_path)
    root = tmp_path / 'run'
    _json(root / 'execution.json', dict(model_files={}, images={k: str(v) for k, v in resolved.items()}, commit_frames=2))
    _json(root / 'assignment-0.json', dict(rows=[0, 1, 2]))
    _, _, tensors = tiny_checkpoint()
    encoder = tiny_encoder(tensors)
    monkeypatch.setattr('drivemm_cache.encoder.VisionEncoder.from_files', classmethod(lambda cls, files, device='cuda': encoder))
    monkeypatch.setattr(worker, 'environment', lambda: dict(gpu='cpu'))
    store.commit(path, [1], encoder.encode_frame(load_frame(frames[1], resolved))[None], worker=9)  # resumed run
    worker.run(path, 0, device='cpu')
    status = json.loads((root / 'status-0.json').read_text())
    assert status['state'] == 'complete' and status['completed'] == 2
    manifest = store.finalize(path, runtime={})
    reader = store.CacheReader(root)
    for i, frame in enumerate(frames):
        np.testing.assert_array_equal(reader[frame], encoder.encode_frame(load_frame(frame, resolved)))
    assert manifest['max_abs'] > 0


def test_notebooks_are_the_builder_output_and_parse():
    import ast
    from scripts.build_drivemm_cache_notebooks import make_notebooks
    for name, notebook in make_notebooks().items():
        saved = json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf-8'))
        assert saved == notebook, f'{name} is stale: run python scripts/build_drivemm_cache_notebooks.py'
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                assert cell['outputs'] == [] and cell['execution_count'] is None
        config = ast.parse(''.join(notebook['cells'][2]['source']))
        top_level = {t.id for node in config.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)}
        assert {'IMAGE_INPUT', 'OUTPUT'} <= top_level, 'configuration must be top-level, not inside the token block'
        setup = ''.join(notebook['cells'][1]['source'])
        assert "SOURCE_BRANCH = 'drivemm-7b'" in setup and "transformers.__version__ != '4.46.3'" in setup
    parity = ''.join(''.join(c['source']) for c in make_notebooks()['kaggle_drivemm_cache_parity.ipynb']['cells'])
    assert "'--no-deps', 'git+https://github.com/zhijian11/RoboTron-Drive@d384f4363f1a882c8e92e96eb60268c84f879eac'" in parity
