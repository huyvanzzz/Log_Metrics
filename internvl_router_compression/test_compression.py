"""Exercise learnable routing with the same pinned dependencies as the notebook."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('internvl_router_reg')
from internvl_benchmark.store import atomic_json, read_json
from internvl_router.data import save_dataset
from internvl_router.pooled import pool_frame
from internvl_router_crb.training import RECIPE10
from internvl_router_crb.model import make_model as baseline
from internvl_router_crb.data import MAX_Q
from . import VARIANTS, LITE
from .model import make_model, last_valid
from .inputs import Inputs, visual_source
from .experiment import fit, lite_gate


def test_slot_geometry_and_conditioning():
    torch.set_num_threads(3)
    torch.manual_seed(12)
    frame = torch.randn(1, 6, 256, 2048, dtype=torch.float16)
    question = torch.randn(2, 5, 2048)
    mask = torch.tensor([[False, True, True, False, False], [True, True, False, True, False]])
    torch.testing.assert_close(last_valid(question, mask), question[[0, 1], [2, 3]])
    with pytest.raises(ValueError):
        last_valid(question, torch.zeros_like(mask))
    torch.manual_seed(42)
    meta = make_model('E1-Meta').eval()
    torch.manual_seed(42)
    conditioned = make_model('E2').eval()
    with torch.no_grad():
        x = meta.project(frame)
        text = meta.question_proj(meta.question_norm(question))
        keys = meta.k_proj(x)
        base = meta.queries(text, mask)
        torch.testing.assert_close(base, conditioned.queries(text, mask))
        z, p = meta.compress(x, keys, base[:1])
        assert p.shape == z.shape == (1,1,6,16,256)
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        torch.testing.assert_close(z[:,0,1], p[:,0,1] @ x[:,1])
        torch.testing.assert_close(meta(frame, question[:1], mask[:1]),
                                   conditioned(frame, question[:1], mask[:1]))
        # Simulate a trained non-zero last FiLM layer and change only padding.
        conditioned.question_conditioner[-1].weight.normal_(std=0.01)
        updated = conditioned.queries(text, mask)
        assert not torch.allclose(updated[0], updated[1])
        changed = text.clone()
        changed[~mask] = 100
        torch.testing.assert_close(updated, conditioned.queries(changed, mask))
        model = make_model('E3', chunk=7).eval()
        queries = model.queries(text[:1], mask[:1])
        z, p = model.compress(x, model.k_proj(x), queries)
        assert z.shape == p.shape == (1,7,6,16,256)
        assert not torch.allclose(p[:,0], p[:,1])
        y = model(frame, question[:1], mask[:1])
        model.chunk = 2
        torch.testing.assert_close(model(frame, question[:1], mask[:1]), y, atol=1e-6, rtol=1e-5)
        model.budget_embeddings.weight[[0,4]] = model.budget_embeddings.weight[[4,0]]
        torch.testing.assert_close(model(frame, question[:1], mask[:1]), y[:,[4,1,2,3,0,5,6]], atol=1e-6, rtol=1e-5)
        question[~mask] = 1234
        torch.testing.assert_close(model(frame, question[:1], mask[:1]), y[:,[4,1,2,3,0,5,6]], atol=1e-6, rtol=1e-5)


def test_full_curve_and_checkpoints(tmp_path):
    torch.set_num_threads(3)
    rng = np.random.default_rng(32)
    n = 12
    raw = rng.standard_normal((2,6,256,2048), dtype='f4').astype('f2')
    np.save(tmp_path/'projected.npy', raw)
    np.save(tmp_path/'pooled.npy', np.stack([pool_frame(frame,4) for frame in raw[::-1]]))
    arrays = dict(frame_row=np.arange(n)%2, q_offsets=np.arange(n+1)*2,
                  q_tokens=np.arange(n*2)%5, split=np.repeat(np.arange(3),4),
                  prompt_length=np.full(n, 1630),
                  delta=rng.random((n,7))*.03 + np.array([.3,.2,.1,.05,.04,.02,.01]))
    save_dataset(tmp_path, arrays, rng.normal(size=(5,2048)), np.arange(5), {})
    for receipt in ('version', 'audit'):
        atomic_json(tmp_path/f'{receipt}.json', dict(test=True))
    inputs = Inputs(tmp_path, dict(path=tmp_path/'projected.npy', index=[1,0]), 'cpu')
    ids = np.array([0,1])
    torch.testing.assert_close(inputs.batch('E2',ids)[0], torch.tensor(raw[::-1].copy()))
    model = make_model('E1')
    ref = baseline('E1', MAX_Q)
    ref.load_state_dict(model.state_dict())
    args = inputs.batch('E1',ids)
    torch.testing.assert_close(model.eval()(*args), ref.eval()(*args), atol=0, rtol=0)
    records = []
    for name in (*VARIANTS, LITE):
        model = make_model(name)
        visual, question, mask = inputs.batch(name, ids)
        assert not visual.requires_grad and not question.requires_grad
        logits = model(visual, question, mask)
        assert logits.shape == (2,7)
        logits.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if name != 'E1':
            assert model.compression_queries.grad.abs().sum() > 0
        recipe = dict(RECIPE10, epochs=1, batch_size=4)
        stats = fit(inputs, tmp_path, name, 42, 64, 'cpu', recipe=recipe)
        assert len(stats) == 2 and np.isfinite(stats[1]['mse'])
        records.extend(stats)
        receipt = read_json(tmp_path/f'{name}_42'/'result.json')
        assert receipt['metrics'] == stats
        assert np.load(tmp_path/f'{name}_42'/'test.npz')['logits'].shape == (4,7)
    assert not lite_gate([], [42])['run']
    for item in records:
        item['mse'] = 0 if (item['variant']=='E3') == (item['split']=='val') else 1
    assert lite_gate(records,[42])['run']
    assert not lite_gate(records,[42,43])['run']


def test_staged_frames_retain_cache_order(tmp_path):
    from internvl_router.pooled import build_pooled
    from internvl_benchmark.cache import CacheReader
    from internvl_router.config import K_VALUES
    from .experiment import compute_cost

    raw = np.zeros((2,6,256,2048), dtype=np.float16)
    raw[1,2,17,0] = 8
    raw[0,3,131,0] = 5
    root = tmp_path/'projected'
    root.mkdir()
    np.save(root/'projected.npy', raw)
    atomic_json(root/'index.json', dict(frameA=1,frameB=0))
    atomic_json(root/'manifest.json', {})
    cache = dict(path=str(root), index=dict(frameA=1,frameB=0), manifest={}, signatures={})
    build_pooled(tmp_path, CacheReader(cache), [1,0], ['frameA','frameB'], 4)
    direct = visual_source(tmp_path, root, False)
    staged = visual_source(tmp_path, root, True)
    for features in (direct, staged):
        indexed = np.load(features['path'], mmap_mode='r')[features['index']]
        np.testing.assert_array_equal(indexed, raw[::-1])
    assert visual_source(tmp_path, root, True) == staged
    assert tuple(K_VALUES) == (8,16,32,64,128,256,512)
    assert compute_cost('E3', [15])[0] > compute_cost('E1-Meta', [15])[0] > compute_cost('E1', [15])[0]


def test_notebook_setup_and_included_modules():
    import ast
    import base64
    import json
    from pathlib import Path
    import zlib

    repo = Path(__file__).resolve().parents[1]
    nb = json.loads((repo/'notebooks/kaggle_router_layer17_metacompress.ipynb').read_text(encoding='utf8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for cell in cells:
        compile(cell,'notebook','exec')
    setup = cells[0]
    assert 'from internvl_benchmark import store' in setup
    assert 'internvl_router_compression' in cells[1]
    encoded = next(node.value for node in ast.walk(ast.parse(setup))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value)>100000)
    embedded = json.loads(zlib.decompress(base64.b64decode(encoded)))
    for file in (repo/'internvl_router_compression').glob('*.py'):
        if not file.name.startswith('test_'):
            assert embedded[file.relative_to(repo).as_posix()] == file.read_text(encoding='utf8')
