"""Unit and integration tests for internvl_map_predictor."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_map_predictor.config import EVAL_SPECS, PREDICTOR_CFG, SCHEMA, validate_eval_specs
from internvl_map_predictor.data import (
    make_stratified_frame_split,
    pack_question_arrays,
    padded_question_batch,
)
from internvl_map_predictor.extract import (
    compute_qcts_from_24layer,
    finalize_24layer_array,
    run_extraction_chunks,
)
from internvl_map_predictor.runtime import build_report


def test_validate_eval_specs():
    specs = validate_eval_specs(EVAL_SPECS)
    assert [(s['name'], s['k'], s['k0'], s['gpu']) for s in specs] == [
        ('MAP_div153', 153, 115, 0),
        ('MAP_div76', 76, 57, 1),
    ]
    with pytest.raises(ValueError):
        validate_eval_specs([dict(name='bad', k=64, k0=65, gpu=0)])
    with pytest.raises(ValueError):
        validate_eval_specs([dict(name='bad_gpu', k=64, k0=48, gpu=2)])


def test_stratified_frame_split_synthetic():
    records = []
    idx = 0
    for log_i in range(4):
        for t in range(20):
            fk = f'log{log_i}_f{t:03d}'
            for qi, qtype in enumerate(('perception', 'prediction', 'planning', 'behavior')):
                q = f'What about <c1,CAM_FRONT,{100.0 + qi:.1f},200.0>?' if (qi % 2 == 0) else 'What is the ego action?'
                records.append(dict(
                    eval_id=idx,
                    question=q,
                    qtype=qtype,
                    frame_key=fk,
                    feature_index=log_i * 20 + t,
                    log=f'log{log_i}',
                    timestamp=t,
                ))
                idx += 1

    split, report = make_stratified_frame_split(records, val_fraction=0.10, chunk_frames=4, seed=42)
    assert split.shape == (len(records),)
    assert report['frame_overlap'] == 0
    assert report['train_rows'] + report['val_rows'] == len(records)
    assert 0.05 <= report['val_row_fraction'] <= 0.15

    # Verify zero frame leakage directly
    tr_frames = {r['frame_key'] for r, s in zip(records, split) if s == 0}
    va_frames = {r['frame_key'] for r, s in zip(records, split) if s == 1}
    assert tr_frames.isdisjoint(va_frames)


def test_stratified_frame_split_real_router_nll():
    from internvl_router.labels import read_table

    nll_path = Path(__file__).resolve().parents[1] / 'router' / 'router_nll.json'
    if not nll_path.is_file():
        pytest.skip('router/router_nll.json not present')
    records = read_table(nll_path)['records']
    assert len(records) == 34138
    split, report = make_stratified_frame_split(records, val_fraction=0.10, chunk_frames=8, seed=42)
    assert split.shape == (34138,)
    assert report['frame_overlap'] == 0
    assert 0.095 <= report['val_row_fraction'] <= 0.105
    assert report['total_frames'] == 3673


def test_pack_and_pad_question_arrays():
    rows = [
        dict(input_ids=[10, 20, 30, 40, 50], question_positions=[1, 3], image_positions=[0, 2, 4]),
        dict(input_ids=[10, 60, 30, 70, 80, 90], question_positions=[1, 3, 5], image_positions=[0, 2, 4]),
    ]
    vocab = np.array([20, 40, 60, 70, 90], dtype=np.int32)
    packed = pack_question_arrays(rows, vocab)
    ids, pos, mask = padded_question_batch(packed, [0, 1])
    assert ids.shape == (2, 3)
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    assert vocab[ids[0, :2]].tolist() == [20, 40]
    assert vocab[ids[1, :3]].tolist() == [60, 70, 90]
    assert pos[0, :2].tolist() == [1, 3]
    assert pos[1, :3].tolist() == [1, 3, 5]


def test_extraction_finalize_and_qcts(tmp_path):
    rng = np.random.default_rng(7)
    n_rows, n_frames, layers, visual = 10, 3, 24, 16
    raw_ref = rng.uniform(0.1, 1.0, size=(n_frames, layers, visual)).astype(np.float32)
    raw_tr = rng.uniform(0.1, 1.0, size=(n_rows, layers, visual)).astype(np.float32)

    # Make layer 5 strongly diverge from ref on every train row
    raw_tr[:, 5, :] = 1e-4
    raw_tr[:, 5, 0] = 10.0

    ref_rows = [dict(eval_id=i, feature_index=i) for i in range(n_frames)]
    tr_rows = [dict(eval_id=i, feature_index=i % n_frames, question='What is ahead?' if i % 2 else 'Check <c1,CAM_FRONT,10.0,20.0>') for i in range(n_rows)]

    class DummyReader:
        def __getitem__(self, idx):
            return np.zeros((visual, 8), dtype=np.float16)

    def fake_extract(data):
        def _fn(model, batch_rows, projected, *, query_chunk_size=8):
            idx = [r['eval_id'] for r in batch_rows]
            return data[idx]
        return _fn

    run_extraction_chunks(tmp_path / 'ref_chunks', ref_rows, [0, 2], 2, None, DummyReader(), batch_size=2, extract_fn=fake_extract(raw_ref))
    run_extraction_chunks(tmp_path / 'tr_chunks', tr_rows, [0, 4, 8], 4, None, DummyReader(), batch_size=2, extract_fn=fake_extract(raw_tr))

    ref_npy = finalize_24layer_array(tmp_path / 'ref_chunks', n_frames, 2, tmp_path / 'ref_mean_attn.npy', layers=layers, visual=visual)
    tr_npy = finalize_24layer_array(tmp_path / 'tr_chunks', n_rows, 4, tmp_path / 'train_mean_attn.npy', layers=layers, visual=visual)
    assert np.load(ref_npy).shape == (n_frames, layers, visual)
    assert np.load(tr_npy).shape == (n_rows, layers, visual)

    slots = np.array([r['feature_index'] for r in tr_rows], dtype=np.int64)
    stats = compute_qcts_from_24layer(
        tr_npy,
        ref_npy,
        slots,
        out_dir=tmp_path / 'qcts',
        block_size=4,
        questions=[r['question'] for r in tr_rows],
    )
    l_star = np.load(tmp_path / 'qcts' / 'l_star.npy')
    p_star = np.load(tmp_path / 'qcts' / 'p_star.npy')
    assert (l_star == 5).all()
    assert p_star.shape == (n_rows, visual)
    assert np.allclose(p_star.sum(axis=-1), 1.0, atol=1e-5)
    assert stats['layer_histogram']['5'] == n_rows


def test_predictor_param_count_rope_and_training(tmp_path):
    torch = pytest.importorskip('torch')
    from internvl_map_predictor.model import (
        AttentionPredictor,
        kl_loss,
        load_predictor,
        predict_test_attention,
        rotate_half_rope,
        train_predictor,
    )

    full_model = AttentionPredictor(**PREDICTOR_CFG)
    assert sum(p.numel() for p in full_model.parameters()) == 1_246_208

    # Verify RoPE norm preservation
    x = torch.randn(2, 5, 16)
    pos = torch.arange(5).unsqueeze(0).expand(2, -1)
    y = rotate_half_rope(x, pos)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)

    # Small synthetic training convergence + save/load + test prediction
    rng = np.random.default_rng(123)
    d_in, visual, n_total = 32, 12, 24
    vocab = np.arange(1, 20, dtype=np.int32)
    emb_table = rng.normal(size=(len(vocab), d_in)).astype(np.float32)

    rows = []
    for i in range(n_total):
        q_len = 3 if i % 2 == 0 else 4
        q_toks = rng.choice(vocab, size=q_len).tolist()
        input_ids = [99] * visual + q_toks
        rows.append(dict(
            input_ids=input_ids,
            image_positions=list(range(visual)),
            question_positions=list(range(visual, visual + q_len)),
        ))

    packed = pack_question_arrays(rows, vocab)
    frame_indices = np.arange(n_total, dtype=np.int64) % 6
    frames = rng.normal(size=(6, visual, d_in)).astype(np.float32)

    class FakeCache:
        def __getitem__(self, idx):
            return frames[idx]

    # Target: peaked at visual token (frame_index % visual)
    p_star = np.full((n_total, visual), 0.01, dtype=np.float32)
    for i in range(n_total):
        p_star[i, int(frame_indices[i])] = 1.0
    p_star /= p_star.sum(axis=-1, keepdims=True)
    p_star_path = tmp_path / 'p_star.npy'
    np.save(p_star_path, p_star)

    split = np.zeros(n_total, dtype=np.int8)
    split[-6:] = 1

    # Patch _load_visual_batch input dim via small predictor_cfg
    pcfg = dict(input_dim=d_in, hidden_dim=16, proj_dim=8, rope_base=1_000_000.0)
    tcfg = dict(epochs=5, batch_size=8, lr=1e-2, weight_decay=0.0, grad_clip=1.0, seed=42)

    # Note: _load_visual_batch reshapes (-1, 2048); use 2048 for direct end-to-end test
    d_full = 2048
    emb_full = rng.normal(scale=0.1, size=(len(vocab), d_full)).astype(np.float32)
    frames_full = rng.normal(scale=0.1, size=(6, visual, d_full)).astype(np.float16)

    class FullCache:
        def __getitem__(self, idx):
            return frames_full[idx]

    pcfg_full = dict(input_dim=d_full, hidden_dim=32, proj_dim=16, rope_base=1_000_000.0)
    summary = train_predictor(
        tmp_path / 'pred',
        train_packed=packed,
        embedding_table=emb_full,
        frame_indices=frame_indices,
        p_star_path=p_star_path,
        split=split,
        cache_reader=FullCache(),
        predictor_cfg=pcfg_full,
        train_cfg=tcfg,
        device='cpu',
    )
    assert summary['history'][-1]['train_kl'] < summary['history'][0]['train_kl']

    loaded, meta = load_predictor(tmp_path / 'pred' / 'best_predictor.pt', device='cpu')
    assert meta['best_epoch'] == summary['best_epoch']
    p_hat = predict_test_attention(loaded, packed, emb_full, FullCache(), frame_indices, batch_size=8, device='cpu')
    assert p_hat.shape == (n_total, visual)
    assert np.allclose(p_hat.sum(axis=-1), 1.0, atol=1e-5)

    # Zero-KL sanity
    p_t = torch.from_numpy(p_star[:4])
    assert float(kl_loss(p_t, p_t.log())) < 1e-6


def test_build_report_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    eval_specs = [
        dict(name='MAP_div153', k=153, k0=115, gpu=0),
        dict(name='MAP_div76', k=76, k0=57, gpu=1),
    ]
    atomic_json(root / 'run.json', dict(schema=SCHEMA, test_count=4, batch_size=2, eval_specs=eval_specs))
    atomic_json(root / 'split_report.json', dict(frame_overlap=0))
    atomic_json(root / 'qcts' / 'qcts_stats.json', dict(count=10))
    atomic_json(root / 'predictor' / 'train_history.json', dict(best_epoch=1))
    (root / 'predictor' / 'best_predictor.pt').write_bytes(b'dummy')
    (root / 'attention_24layer').mkdir()
    np.save(root / 'attention_24layer' / 'train_mean_attn.npy', np.zeros((2, 2, 2), dtype=np.float16))

    for spec in eval_specs:
        bdir = root / 'configs' / spec['name'] / 'batches'
        for s in (0, 2):
            atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
                dict(sample_id=f's{s}', eval_id=s, question='q', reference='yes', prediction='yes'),
                dict(sample_id=f's{s+1}', eval_id=s + 1, question='q', reference='no', prediction='no'),
            ])
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(start=s, count=2, elapsed_s=1.5))

    def fake_score(preds, count):
        assert len(preds) == count == 4
        return dict(
            metrics={'BLEU-1': 0.6, 'BLEU-2': 0.5, 'BLEU-3': 0.4, 'BLEU-4': 0.3, 'METEOR': 0.35, 'ROUGE-L': 0.7, 'CIDEr': 3.2},
            acc=dict(
                overall=dict(acc=0.85, correct=17, count=20),
                yes_no=dict(acc=0.86, correct=12, count=14),
                labels=dict(acc=0.83, correct=5, count=6),
            ),
        )

    out = build_report(root, score_fn=fake_score)
    assert Path(out['summary_csv']).is_file()
    assert Path(out['report_json']).is_file()
    with zipfile.ZipFile(out['zip_path']) as zf:
        names = set(zf.namelist())
    assert 'summary.csv' in names
    assert 'report.json' in names
    assert 'predictor/best_predictor.pt' in names
    assert 'configs/MAP_div153/predictions.jsonl' in names
    assert 'configs/MAP_div76/predictions.jsonl' in names
    assert not any(n.startswith('attention_24layer/') for n in names)


def test_e1_nested_split_exact_50pct():
    from internvl_map_predictor.e1_split import E1_SPLIT, E1_TRAIN_50_SHA256, make_e1_nested_split
    from internvl_router.labels import read_table

    assert len(E1_SPLIT) == 34138
    assert np.bincount(E1_SPLIT).tolist() == [27313, 3412, 3413]

    nll_path = Path(__file__).resolve().parents[1] / 'router' / 'router_nll.json'
    if not nll_path.is_file():
        pytest.skip('router/router_nll.json not present')
    records = read_table(nll_path)['records']
    split, report = make_e1_nested_split(records, rate=50, seed=42)
    assert split.shape == (34138,)
    assert int((split == 0).sum()) == 13657
    assert int((split == 1).sum()) == 3412
    assert int((split == 2).sum()) == 3413
    assert int((split == -1).sum()) == 13656
    assert report['frame_overlap'] == 0
    assert report['selected_train_sha256'] == E1_TRAIN_50_SHA256
    assert np.array_equal(np.flatnonzero(split == 1), np.flatnonzero(E1_SPLIT == 1))
    assert np.array_equal(np.flatnonzero(split == 2), np.flatnonzero(E1_SPLIT == 2))
