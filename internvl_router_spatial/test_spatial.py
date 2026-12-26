"""Run with the same layer-17 checkout and overlay as the Kaggle setup."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('internvl_router_reg')
from internvl_router.config import K_VALUES
from internvl_router.selection import stable_order
from internvl_benchmark.store import atomic_json
from internvl_router.data import save_dataset
from .features import masks_from_order, spatial_features, Inputs
from .experiment import RECIPE10, fit
from .model import make_router
from . import VARIANTS


def test_regions_and_original_tie_break():
    scores = np.zeros((2, 1536), dtype='float32')
    # First 8 span cameras, the horizontal/vertical cell boundaries and an exact tie.
    selected = [0, 3, 4, 16, 64, 256, 260, 1535]
    scores[0, selected] = 0.01
    order = torch.tensor(stable_order(scores), dtype=torch.long)
    masks = masks_from_order(order)
    assert masks.sum((2, 3)).tolist() == [list(K_VALUES)] * 2
    assert masks[1, 0, 0].sum() == masks[1, 0, 1].sum() == 4
    frame = torch.zeros(6, 256, 2)
    frame[..., 0] = 1
    frame[0, [0, 3, 16]] = torch.tensor([0., 1.])
    features = spatial_features(frame, order)
    assert features.shape == (2, 7, 96, 3)
    assert features[0, 0, [0, 1, 4, 16, 17, 95], 0].tolist() == [3/16] + [1/16]*5
    assert features[0, 0, 2].tolist() == [0, 0, 1]
    assert features[0, 0, 0, 1].item() == pytest.approx(1 - 3/np.sqrt(178))
    assert features[0, 0, 1, 1] == 0


def test_matched_channels_and_training(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(7)
    n = 18
    data = dict(frame_row=np.arange(n)%6, q_offsets=np.arange(n+1)*2,
                q_tokens=np.arange(n*2)%5, split=np.repeat(np.arange(3), 6),
                prompt_length=np.full(n, 1640), delta=rng.random((n, 7)) * 0.2)
    np.save(tmp_path/'pooled.npy', rng.normal(size=(6, 6, 16, 2048)).astype('f2'))
    np.save(tmp_path/'spatial.npy', rng.random((n, 7, 96, 3)).astype('f2'))
    save_dataset(tmp_path, data, rng.normal(size=(5, 2048)), np.arange(5), {})
    atomic_json(tmp_path/'audit.json', dict(features=dict(sha='fixture')))
    atomic_json(tmp_path/'version.json', {})
    inputs = Inputs(tmp_path, 'cpu')
    for name in VARIANTS:
        model = make_router(name).eval()
        with torch.no_grad():
            args = inputs.batch(name, np.arange(2))
            z = model(*args)
            assert z.shape == (2,7)
            if name.startswith('E5'):
                changed = args[2].clone()
                changed[..., 1:] = 0
                masked = model(args[0], args[1], changed)
                assert torch.equal(z, masked) == (name != 'E5c')
                changed.zero_()
                assert torch.equal(z, model(args[0], args[1], changed)) == (name == 'E5a')
        recipe = dict(RECIPE10, epochs=1, batch_size=3)
        results = fit(inputs, tmp_path, name, 42, 64, 'cpu', recipe)
        assert all(np.isfinite(r['mae']) for r in results)
        if name == 'E5c':
            assert len(results) == 7
            assert (tmp_path/'E5c_42/checkpoints/best.pt').is_file()
            again = fit(inputs, tmp_path, name, 42, 64, 'cpu', recipe)
            assert results[1]['mae'] == again[1]['mae']


def test_alpha07_targets_preferred_and_checked(tmp_path, monkeypatch):
    import router_kaggle as rk
    from internvl_benchmark.store import atomic_jsonl, digest
    from .prepare import find_layer17_target, ranking, ALPHA07_DATASET

    rows = [dict(sample_id=str(i), frame_key='frame') for i in range(2)]
    provenance = dict(subset_id='qa', model='frozen', cache_id='cache', dependency_revision='rev')
    policy = dict(provenance, target_schema=rk.TARGET_POLICY['schema'], targets_sha256='original')
    root = tmp_path/ALPHA07_DATASET/rk.TARGET_DIRECTORY
    root.mkdir(parents=True)
    values = np.zeros((2, 1536), dtype=np.float32)
    values[0, 123] = values[1, 321] = .3
    np.save(root/'targets.npy', values)
    atomic_jsonl(root/'samples.jsonl', rk.mapping_for(rows))
    meta = dict(policy=rk.target_spec(2, provenance), samples_sha256=digest(root/'samples.jsonl'),
                targets_sha256=digest(root/'targets.npy'))
    atomic_json(root/'manifest.json', meta)
    # Another mounted dataset has the old NLL digest. The alpha07 export takes precedence.
    old = tmp_path/'old'
    old.mkdir()
    np.save(old/'targets.npy', values)
    atomic_json(old/'manifest.json', dict(meta, targets_sha256='original'))
    assert find_layer17_target('', policy, tmp_path) == root
    assert find_layer17_target(root/'targets.npy', policy) == root
    assert find_layer17_target(root.parent, policy) == root
    monkeypatch.setattr(rk, 'read_subset', lambda *args: (rows, {}, 'qa'))
    monkeypatch.setattr(rk, 'cache_id', lambda cache: 'cache')
    monkeypatch.setattr(rk, 'run_parallel', lambda *a, **kw: pytest.fail('Unexpected recomputation'))
    data, signature = ranking(None, policy, root, tmp_path, {}, '')
    assert signature == meta['targets_sha256']
    assert stable_order(data)[:, 0].tolist() == [123, 321]
    rows.reverse()
    with pytest.raises(ValueError):
        ranking(None, policy, root, tmp_path, {}, '')


def test_layer17_export_independent_of_nll_file_hash(tmp_path, monkeypatch):
    from . import prepare
    from internvl_benchmark.store import atomic_jsonl, digest
    folder = tmp_path/'layer17'
    folder.mkdir()
    model = dict(revision='frozen')
    policy = dict(model=model, cache_id='cache', targets_sha256='original-nll-ranking')
    atomic_json(folder/'manifest.json', dict(schema='internvl-router-attn-v1', complete=True))
    meta = dict(layer=17, source=dict(model=model, label_manifest_cache_id='cache'))
    atomic_json(folder/'metadata.json', meta)
    samples = [dict(eval_id=i, sample_id=f'router-{i:05d}', feature_key=str(i), prompt_length=1600+i)
               for i in range(2)]
    atomic_jsonl(folder/'samples.jsonl', samples)
    scores = np.zeros((2, 1536), np.float32)
    scores[0, -1] = scores[1, 0] = 0.1
    np.save(folder/'attention.npy', scores)
    monkeypatch.setattr(prepare, 'ATT_SHA', digest(folder/'attention.npy'))
    monkeypatch.setattr(prepare, 'SAMPLES_SHA', digest(folder/'samples.jsonl'))
    records = [dict(frame_key='0'), dict(frame_key='1')]
    path = prepare.find_attention('', tmp_path)
    values, lengths = prepare.layer17_export(path, records, policy)
    assert lengths.tolist() == [1600, 1601]
    assert stable_order(values)[:, 0].tolist() == [1535, 0]
    with pytest.raises(ValueError, match='QA'):
        prepare.layer17_export(folder, records[::-1], policy)
    atomic_json(folder/'metadata.json', dict(meta, layer=16))
    with pytest.raises(ValueError, match='Layer-17'):
        prepare.layer17_export(path, records, policy)


def test_frame_cache_roundtrip(tmp_path, monkeypatch):
    from internvl_benchmark.cache import CacheReader
    from internvl_router.pooled import build_pooled
    from internvl_router_crb.data import NLL_SHA, CACHE_ID
    from .features import extract
    from . import prepare
    from internvl_benchmark.store import read_json

    frame = np.ones((1, 6, 256, 2048), dtype=np.float16)
    np.save(tmp_path/'projected.npy', frame)
    receipt = dict(path=str(tmp_path), index={'f': 0}, manifest={}, signatures={})
    build_pooled(tmp_path, CacheReader(receipt), [0], ['f'], 4)
    split = np.arange(3)
    monkeypatch.setattr(prepare, 'SPLIT', split)
    arrays = dict(frame_row=np.zeros(3, dtype=int), split=split)
    save_dataset(tmp_path, arrays, np.ones((1,2048)), np.arange(1), {})
    scores = np.zeros((3, 1536), np.float32)
    scores[1, :8] = .01
    scores[2, -8:] = .01
    extract(tmp_path, receipt, scores, 'rank', 'cpu')
    cached = np.load(tmp_path/'spatial.npy')
    assert cached[1,0,0,0] == cached[2,0,95,0] == .25
    assert cached[2,0,0,0] == 0
    np.save(tmp_path/'split.npy', split)
    out = tmp_path/'output'
    out.mkdir()
    for folder in (out, tmp_path):
        atomic_json(folder/'version.json', {})
    atomic_json(tmp_path/'inputs_meta.json', dict(nll=NLL_SHA))
    atomic_json(tmp_path/'audit.json', dict(nll=NLL_SHA, cache=CACHE_ID, layer=17, attention_sha256='rank',
                                           features=read_json(tmp_path/'spatial.json')))
    assert prepare.restore_features(tmp_path, out) == tmp_path
    audit = read_json(tmp_path/'audit.json')
    atomic_json(tmp_path/'audit.json', dict(audit, attention_sha256='wrong'))
    with pytest.raises(ValueError):
        prepare.restore_features(tmp_path, out)
