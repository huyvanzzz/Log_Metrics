import json
import math
import numpy as np
import pytest
from internvl_benchmark.cache import CAMERAS, frame_key
from internvl_router import labels, split as splitter
from internvl_router.config import CAMERA_KEYS, K_VALUES
from internvl_router.data import pack_ragged, padded_batch


def cams(log, stamp, tag=''):
    return {raw: f'data/nuscenes/samples/{raw}/{log}__{raw}__{stamp}{tag}.jpg' for _, raw in CAMERA_KEYS}


def table_row(log, stamp, nll, ref=1.0, qtype='perception', q='Q?', a='A'):
    qa = dict(Q=q, A=a, question_type=qtype, nll_ref=ref, C=None, con_up=None, con_down=None, cluster=None, layer=None)
    qa.update({f'nll_{k}': v for k, v in zip(K_VALUES, nll)})
    return [qa, cams(log, stamp)]


def write_table(path, rows):
    path.write_text(json.dumps(rows), encoding='utf-8')
    return path


def test_first_pass_label_rule_and_fallback():
    eps = -math.log(.95)
    delta = np.array([
        [eps - 1e-3] + [0.0] * 6,          # passes already at K=8
        [1, 1, eps - 1e-3, 0, 0, 0, 0],    # first pass at K=32 (class 2)
        [1, .5, 1, .5, 1, 1, 1],           # never passes -> K=512 fallback
        [-0.2, 5, 5, 5, 5, 5, 5],          # negative delta (better than reference) passes
        [1, 1, 1, 1, 1, 1, eps - 1e-3],    # only the largest budget passes
        [eps + 1e-3, eps + 1e-3, eps + 1e-3, eps + 1e-3, eps + 1e-3, eps + 1e-3, eps + 1e-3],
    ])
    assert labels.first_pass_labels(delta, .95).tolist() == [0, 2, 6, 0, 6, 6]
    assert labels.failure_mask(delta, .95).tolist() == [False, False, True, False, False, True]
    # a later pass does not rescue an earlier miss, and the rule is "smallest passing" not "robust"
    noisy = np.array([[1, 0.01, 1, 0.01, 0.01, 0.01, 0.01]])
    assert labels.first_pass_labels(noisy, .95).tolist() == [1]
    with pytest.raises(ValueError):
        labels.first_pass_labels(delta, 1.0)


def test_degradation_and_cvar():
    assert labels.degradation(np.array([0.0, -1.0, math.log(2)])).tolist() == pytest.approx([0.0, 0.0, 0.5])
    values = np.arange(100) / 100
    assert labels.cvar(values) == pytest.approx(values[-5:].mean())
    assert labels.cvar(np.array([.3])) == pytest.approx(.3)


def test_camera_frame_key_matches_repo_frame_key():
    c = cams('n008-log', 1538986221762460)
    expected = frame_key({name: c[raw] for name, raw in CAMERA_KEYS})
    assert labels.camera_frame_key(c) == expected
    assert [name for name, _ in CAMERA_KEYS] == list(CAMERAS)
    with pytest.raises(ValueError):
        labels.camera_frame_key({**c, 'CAM_FRONT': '/abs/path.jpg'})


def test_read_table_pins_hash_count_and_parses_frames(tmp_path):
    rows = [table_row('logA', 1000000, [.5] * 7), table_row('logA', 4000000, [.1] * 7, q='Q2')]
    path = write_table(tmp_path / 'router_nll.json', rows)
    table = labels.read_table(path, expected_sha=None, expected_count=2)
    first = table['records'][0]
    assert first['log'] == 'logA' and first['timestamp'] == 1000000 and first['nll'].shape == (7,)
    assert table['records'][0]['frame_key'] != table['records'][1]['frame_key']
    with pytest.raises(ValueError, match='pinned file'):
        labels.read_table(path, expected_sha='0' * 64, expected_count=2)
    with pytest.raises(ValueError, match='row count'):
        labels.read_table(path, expected_sha=None, expected_count=3)
    nan_rows = [table_row('l', 1000000, [float('nan')] + [0] * 6)]
    with pytest.raises(ValueError, match='non-finite'):
        labels.read_table(write_table(tmp_path / 'bad.json', nan_rows).with_suffix('.json'), expected_sha=None, expected_count=1)
    rows[0][0]['nll_8'] = None
    with pytest.raises((TypeError, ValueError)):
        labels.read_table(write_table(tmp_path / 'nan.json', rows), expected_sha=None, expected_count=2)


def test_attach_prepared_joins_on_frame_question_answer(tmp_path):
    rows = [table_row('logA', 1000000, [.5] * 7, q='Q1', a='A1'), table_row('logA', 1000000, [.5] * 7, q='Q2', a='A2'),
            table_row('logA', 1000000, [.5] * 7, q='Q2', a='A2')]
    records = labels.read_table(write_table(tmp_path / 't.json', rows), expected_sha=None, expected_count=3)['records']
    c = cams('logA', 1000000)
    prepared = [dict(question='Q2', answer='A2', camera_paths={n: c[r] for n, r in CAMERA_KEYS}, split='train'),
                dict(question='Q1', answer='A1', camera_paths={n: c[r] for n, r in CAMERA_KEYS}, split='train')]
    index, duplicates = labels.attach_prepared(records, prepared)
    assert index.tolist() == [1, 0, 0] and duplicates == 1
    with pytest.raises(ValueError, match='no prepared'):
        labels.attach_prepared(records, prepared[:1])
    with pytest.raises(ValueError, match='requested split'):
        labels.attach_prepared(records, [dict(prepared[0], split='test')])


def synthetic_records(logs=4, frames=40, per_frame=3, seed=0):
    rng = np.random.default_rng(seed)
    records, classes = [], []
    for li in range(logs):
        for fi in range(frames):
            stamp = 1_000_000_000 + li * 10**11 + fi * 3_000_000
            c = cams(f'log{li}', stamp)
            key = labels.camera_frame_key(c)
            for qi in range(per_frame):
                records.append(dict(frame_key=key, log=f'log{li}', timestamp=stamp, qtype=['perception', 'prediction', 'planning'][qi % 3],
                                    question=f'q{qi}', answer='a'))
                classes.append(int(rng.choice(7, p=[.6, .08, .06, .05, .08, .07, .06])))
    return records, np.array(classes)


def test_split_is_frame_disjoint_deterministic_and_contiguous():
    records, classes = synthetic_records()
    a = splitter.make_split(records, classes, chunk_frames=5, seed=3)
    b = splitter.make_split(records, classes, chunk_frames=5, seed=3)
    assert (a['row_split'] == b['row_split']).all()
    assert splitter.split_identity(a, records) == splitter.split_identity(b, records)
    frame_of = {}
    for i, r in enumerate(records):
        frame_of.setdefault(r['frame_key'], set()).add(int(a['row_split'][i]))
    assert all(len(v) == 1 for v in frame_of.values())            # no frame is split across partitions
    for chunk in a['chunks']:                                       # chunks are consecutive, time-ordered frames of one log
        stamps = [a['frames'][i]['timestamp'] for i in chunk]
        assert len({a['frames'][i]['log'] for i in chunk}) == 1 and stamps == sorted(stamps) and len(chunk) <= 5
        assert len({int(a['frame_split'][i]) for i in chunk}) == 1  # a chunk lives in one partition
    report = splitter.split_report(records, classes, a)
    assert sum(report['rows']) == len(records)
    assert report['rows'][0] > report['rows'][1] and report['rows'][0] > report['rows'][2]
    assert report['max_class_relative_error'] < .5
    assert not np.array_equal(a['row_split'], splitter.make_split(records, classes, chunk_frames=5, seed=4)['row_split'])


def test_split_embargo_drops_held_out_edges():
    records, classes = synthetic_records()
    plain = splitter.make_split(records, classes, chunk_frames=6, seed=1)
    cut = splitter.make_split(records, classes, chunk_frames=6, seed=1, embargo=1)
    assert (cut['row_split'] == -1).sum() > 0
    train = plain['row_split'] == 0
    assert (cut['row_split'][train] == 0).all()                      # train frames are never embargoed
    assert (cut['row_split'] >= 0).sum() < (plain['row_split'] >= 0).sum()


def test_nearest_gap_seconds_and_summary():
    gaps = splitter.nearest_gap_seconds([('a', 10_000_000), ('a', 100_000_000), ('b', 5)], [('a', 4_000_000), ('a', 12_000_000)])
    assert gaps.tolist() == pytest.approx([2.0, 88.0])             # unknown log is skipped
    summary = splitter.gap_summary(gaps)
    assert summary['count'] == 2 and summary['within_3s'] == .5


def test_ragged_padding_roundtrip():
    offsets, values = pack_ragged([[5, 6, 7], [8], [9, 10]])
    ids, mask = padded_batch(offsets, values, np.array([2, 0]))
    assert ids.tolist() == [[9, 10, 0], [5, 6, 7]] and mask.tolist() == [[True, True, False], [True, True, True]]
    ids, mask = padded_batch(offsets, values, np.array([1]))
    assert ids.tolist() == [[8]] and mask.tolist() == [[True]]


def test_table_hash_ignores_only_line_endings(tmp_path):
    lf, crlf, changed = tmp_path / 'lf.json', tmp_path / 'crlf.json', tmp_path / 'changed.json'
    lf.write_bytes(b'[\n [1]\n]\n')
    crlf.write_bytes(b'[\r\n [1]\r\n]\r\n')
    changed.write_bytes(b'[\n [2]\n]\n')
    assert labels.canonical_sha256(lf) == labels.canonical_sha256(crlf) != labels.canonical_sha256(changed)
    import hashlib
    assert labels.canonical_sha256(lf) == hashlib.sha256(lf.read_bytes()).hexdigest()


def test_the_real_router_table_matches_the_pin_with_either_line_ending():
    from pathlib import Path
    from internvl_router.config import ROUTER_NLL_SHA256
    path = Path('router/router_nll.json')
    if not path.exists():
        pytest.skip('router table not present')
    assert labels.canonical_sha256(path) == ROUTER_NLL_SHA256
