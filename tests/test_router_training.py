import json
from pathlib import Path
import numpy as np
import pytest
import torch
from internvl_router import checkpoint as store
from internvl_router import data as dataset_io
from internvl_router import pooled
from internvl_router.model import Router
from internvl_router.train_worker import train_and_evaluate
from internvl_router.training import evaluate_rows, seed_everything, train

SMALL = dict(d_in=24, d_model=16, heads=4, ffn=32, layers=2, bottleneck=8, dropout=0.1)
RECIPE = dict(epochs=3, batch_size=8, lr=3e-3, weight_decay=0.0, gamma=.9, clip=1.0, seed=42, precision='fp32', tf32=False)
CELLS, N = 4, 48


def toy(seed=0):
    g = np.random.default_rng(seed)
    classes = g.integers(0, 7, N)
    visual = g.normal(size=(N, 6, CELLS, 24)).astype(np.float32)
    visual[:, :, :, 0] += classes[:, None, None] * .8        # the class is recoverable from the visual tokens
    question = g.normal(size=(N, 3, 24)).astype(np.float32)
    delta = np.abs(g.normal(size=(N, 7)))
    return classes, visual, question, delta


def make_model():
    seed_everything(42)
    return Router(cells=CELLS, max_question=3, arch=SMALL)


def batch_fn(visual, question):
    return lambda rows: (torch.from_numpy(visual[rows]), torch.from_numpy(question[rows]), torch.ones(len(rows), 3, dtype=torch.bool))


def run_training(folder, loss='corn', *, stop_after=None, model=None, recipe=RECIPE, fingerprint='fp', evaluate=None, fn=None):
    classes, visual, question, delta = toy()
    model = model or make_model()
    fn = fn or batch_fn(visual, question)
    rows = np.arange(40)
    val = np.arange(40, N)
    evaluate = evaluate or (lambda m: evaluate_rows(m, fn, val, loss_name=loss, classes=classes[val], delta=delta[val],
                                                    prompt_length=np.full(len(val), 1700), question_tokens=np.full(len(val), 3),
                                                    cells=CELLS, threshold=.5)[0])
    return model, train(folder, loss_name=loss, model=model, batch_fn=fn, train_rows=rows, train_classes=classes[rows], evaluate=evaluate,
                        recipe=recipe, fingerprint=fingerprint, stop_after=stop_after)


@pytest.mark.parametrize('loss', ['corn', 'bce'])
def test_training_learns_and_writes_checkpoints(tmp_path, loss):
    _, result = run_training(tmp_path, loss, recipe=dict(RECIPE, epochs=8))
    assert result['complete'] and len(result['history']) == 8
    assert result['history'][-1]['train_loss'] < result['history'][0]['train_loss']
    for name in ('latest.pt', 'best.pt'):
        assert (tmp_path / 'checkpoints' / name).exists()
    lines = (tmp_path / 'training.jsonl').read_text().splitlines()
    assert len(lines) == 8 and json.loads(lines[0])['epoch'] == 1
    assert result['best']['epoch'] == min(result['history'], key=lambda r: (r['val_mae'], r['val_loss']))['epoch']
    assert (tmp_path / 'training_complete.json').exists()
    # lr follows ExponentialLR(gamma) stepped once per completed epoch
    assert [r['lr'] for r in result['history']][:3] == pytest.approx([3e-3 * .9 ** k for k in (1, 2, 3)])


def test_resume_after_cooperative_stop_is_bit_exact(tmp_path):
    full_model, full = run_training(tmp_path / 'full')
    _, partial = run_training(tmp_path / 'split', stop_after=1)
    assert partial == dict(complete=False, epochs_done=1)
    fresh = make_model()                                   # a cold process: new model object, new RNG state
    torch.manual_seed(999)                                  # must be overwritten by the restored RNG state
    resumed_model, resumed = run_training(tmp_path / 'split', model=fresh)
    strip = lambda history: [{k: v for k, v in row.items() if k != 'seconds'} for row in history]   # wall clock is not deterministic
    assert resumed['complete'] and strip(resumed['history']) == strip(full['history'])
    for (name, a), (_, b) in zip(full_model.state_dict().items(), resumed_model.state_dict().items()):
        assert torch.equal(a, b), name
    assert full['best'] == resumed['best']


def test_best_checkpoint_is_selected_by_validation_mae_then_loss(tmp_path):
    script = iter([(.5, 1.0), (.3, 2.0), (.3, 1.5), (.4, .1)])

    def evaluate(model):
        mae, loss = next(script)
        return dict(loss=loss, mae=mae, accuracy=0., router=dict(mean_k=1., deg_pct=1., cvar95_pct=1.))

    _, result = run_training(tmp_path, recipe=dict(RECIPE, epochs=4), evaluate=evaluate)
    assert result['best'] == dict(epoch=3, mae=.3, loss=1.5)       # equal MAE -> lower loss wins; later worse epochs ignored
    assert store.load(tmp_path / 'checkpoints' / 'best.pt')['epoch'] == 3
    assert store.load(tmp_path / 'checkpoints' / 'latest.pt')['epochs_done'] == 4


def test_nonfinite_loss_raises_before_any_update(tmp_path):
    classes, visual, question, _ = toy()
    visual = visual.copy()
    visual[:8] = np.nan
    model = make_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(FloatingPointError):
        run_training(tmp_path, model=model, fn=batch_fn(visual, question), recipe=dict(RECIPE, batch_size=40))
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert not (tmp_path / 'checkpoints' / 'latest.pt').exists()


def test_identity_mismatch_and_completed_runs(tmp_path):
    run_training(tmp_path, stop_after=1)
    with pytest.raises(ValueError, match='identity'):
        run_training(tmp_path, fingerprint='other')
    run_training(tmp_path)
    again = run_training(tmp_path)[1]                         # completed: returned without training
    assert again['complete'] and len(again['history']) == 3
    with pytest.raises(ValueError, match='another identity'):
        run_training(tmp_path, fingerprint='other')


def test_invalid_recipe_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_training(tmp_path, recipe=dict(RECIPE, precision='bf16'))
    with pytest.raises(ValueError):
        run_training(tmp_path, recipe={k: v for k, v in RECIPE.items() if k != 'clip'})


def test_pool_frame_averages_2x2_cells_in_row_major_order():
    frame = np.zeros((6, 256, 2048), dtype=np.float16)
    frame[:, 0, 0], frame[:, 1, 0], frame[:, 16, 0], frame[:, 17, 0] = 1, 2, 3, 6       # top-left 2x2 block
    frame[:, 2, 1] = 8                                                                    # first row, cell (0,1)
    frame[:, 255, 5] = 4
    out = pooled.pool_frame(frame, 2)
    assert out.shape == (6, 64, 2048) and out.dtype == np.float16
    assert out[0, 0, 0] == 3.0 and out[3, 1, 1] == 2.0 and out[5, 63, 5] == 1.0
    assert np.array_equal(pooled.pool_frame(frame, 1), frame)
    assert pooled.pool_frame(frame, 4).shape == (6, 16, 2048)
    with pytest.raises(ValueError):
        pooled.pool_frame(frame, 3)
    with pytest.raises(ValueError):
        pooled.pool_frame(frame[:, :200], 2)


class FakeReader:
    manifest = {'fingerprint': 'cache-fp'}

    def __init__(self, count=5):
        self.frames = [np.random.default_rng(i).normal(size=(6, 256, 2048)).astype(np.float16) for i in range(count)]

    def __getitem__(self, i):
        return self.frames[i]


def test_build_pooled_is_resumable_and_detects_corruption(tmp_path):
    reader, keys, indices = FakeReader(), [f'k{i}' for i in range(5)], [4, 3, 2, 1, 0]

    class Stop(Exception):
        pass

    def interrupt(done):
        if done == 2:
            raise Stop

    with pytest.raises(Stop):
        pooled.build_pooled(tmp_path, reader, indices, keys, 2, chunk=2, progress=interrupt)
    assert json.loads((tmp_path / 'pooled.json').read_text())['complete'] is False
    pooled.build_pooled(tmp_path, reader, indices, keys, 2, chunk=2)
    state = pooled.verify_pooled(tmp_path, expected_pool=2)
    array = np.load(tmp_path / 'pooled.npy')
    assert np.array_equal(array[0], pooled.pool_frame(reader[4], 2)) and len(state['frame_sha256']) == 5
    pooled.verify_pooled_sample(tmp_path, every=2)
    with pytest.raises(ValueError):
        pooled.build_pooled(tmp_path, reader, indices, keys, 4, chunk=2)             # other identity
    with pytest.raises(ValueError):
        pooled.verify_pooled(tmp_path, expected_pool=4)
    mapped = np.load(tmp_path / 'pooled.npy', mmap_mode='r+')
    mapped[2, 0, 0, 0] += 1
    mapped.flush()
    del mapped
    with pytest.raises(ValueError, match='checksum'):
        pooled.verify_pooled(tmp_path)
    with pytest.raises(ValueError, match='corrupt'):
        pooled.build_pooled(tmp_path, reader, indices, keys, 2, chunk=2)
    with pytest.raises(ValueError, match='unique'):
        pooled.build_pooled(tmp_path / 'x', reader, indices, ['a'] * 5, 2)


def tiny_dataset(tmp_path, rows=40, test_rows=6):
    g = np.random.default_rng(3)
    q_offsets, q_tokens = dataset_io.pack_ragged([list(g.integers(0, 20, g.integers(2, 6))) for _ in range(rows)])
    t_offsets, t_tokens = dataset_io.pack_ragged([list(g.integers(0, 20, g.integers(2, 6))) for _ in range(test_rows)])
    classes = g.integers(0, 7, rows)
    arrays = dict(cls=classes.astype(np.int8), delta=np.abs(g.normal(size=(rows, 7))), split=np.array([0] * 28 + [1] * 6 + [2] * 6, dtype=np.int8),
                  qtype=np.zeros(rows, np.int8), prompt_length=np.full(rows, 1700, np.int32), q_offsets=q_offsets, q_tokens=q_tokens,
                  frame_row=(np.arange(rows) % 4).astype(np.int32), test_prompt_length=np.full(test_rows, 1700, np.int32),
                  test_q_offsets=t_offsets, test_q_tokens=t_tokens, test_frame_row=(4 + np.arange(test_rows) % 2).astype(np.int32))
    embedding = g.normal(size=(20, 2048)).astype(np.float16)
    meta = dict(cells=64, max_question=6)
    dataset_io.save_dataset(tmp_path / 'prepared', arrays, embedding, np.arange(20, dtype=np.int32), meta)
    pooled.build_pooled(tmp_path / 'prepared', FakeReader(6), list(range(6)), [f'f{i}' for i in range(6)], 2)
    return dataset_io.load_dataset(tmp_path / 'prepared')


def test_dataset_roundtrip_detects_tampering(tmp_path):
    dataset = tiny_dataset(tmp_path)
    assert dataset['arrays']['cls'].shape == (40,) and dataset['embedding'].shape == (20, 2048)
    with (tmp_path / 'prepared' / 'vocab.npy').open('r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'\x07')
    with pytest.raises(ValueError, match='checksum'):
        dataset_io.load_dataset(tmp_path / 'prepared')


@pytest.mark.parametrize('loss', ['corn', 'bce'])
def test_worker_body_trains_evaluates_and_predicts_official_rows(tmp_path, loss):
    dataset = tiny_dataset(tmp_path)
    run = dict(policy=dict(recipe=dict(RECIPE, epochs=2, batch_size=8), decode_threshold=.5), identities=dict(train={loss: 'fp-' + loss}))
    events = []
    result = train_and_evaluate(tmp_path, run, loss, dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu', lambda **kw: events.append(kw), lambda: None)
    folder = tmp_path / 'train' / loss
    assert result['complete'] and result['offline']
    offline = json.loads((folder / 'offline.json').read_text())
    assert offline['best']['epoch'] in (1, 2) and offline['val']['rows'] == 6 and offline['test']['rows'] == 6
    assert set(offline['sweep']) == {'val', 'test'} and len(offline['sweep']['val']) == 5
    classes = np.load(folder / 'official_classes.npy')
    logits = np.load(folder / 'official_logits.npy')
    assert classes.shape == (6,) and logits.shape == (6, 6) and classes.dtype == np.int8 and ((0 <= classes) & (classes <= 6)).all()
    assert offline['official']['histogram'] == np.bincount(classes, minlength=7).tolist()
    assert any(e.get('stage') == 'offline_eval' for e in events) and any('parameters' in e for e in events)
    for name in ('val', 'test'):
        saved = np.load(folder / f'offline_{name}.npz')
        assert saved['logits'].shape[1] == 6 and len(saved['rows']) == 6
    # the worker is idempotent: a second call returns the stored result without retraining
    again = train_and_evaluate(tmp_path, run, loss, dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu', lambda **kw: None, lambda: None)
    assert again['complete']
