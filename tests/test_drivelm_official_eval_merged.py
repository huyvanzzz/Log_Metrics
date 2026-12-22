from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from internvl_drivelm_official_eval import build_eval_set as bes
from internvl_drivelm_official_eval import build_merged_eval_set as merged
from internvl_drivelm_official_eval.config import DATA_DIR
from test_drivelm_official_eval import EXCL, _frame, _rows, _val

TRAIN = Path(os.environ.get('DRIVELM_TRAIN_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_train_nus.json'))
VAL = Path(os.environ.get('DRIVELM_VAL_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_val_nus_q_only.json'))
TEST = Path(os.environ.get('PREPARED_TEST_JSONL', ''))
VAL_ROWS = Path(os.environ.get('PREPARED_VAL_JSONL', ''))


def _split_rows(train, split):
    rows = _rows(train)
    for i, r in enumerate(rows):
        r.update(sample_id=f'{split}-{i}', eval_id=i, split=split)
    return rows


def _toy():
    train = {'s1': {'key_frames': {'f1': _frame('A'), 'f2': _frame('B')}},
             'sv': {'key_frames': {'f3': _frame('C')}},
             'other': {'key_frames': {'f9': _frame('Z')}}}
    test_rows = _split_rows({'s1': train['s1']}, 'test')
    val_rows = _split_rows({'sv': train['sv']}, 'val')
    return train, test_rows, val_rows


def _build(**kw):
    train, test_rows, val_rows = _toy()
    return merged.build_merged(test_rows, val_rows, train, _val(), excluded=EXCL, **kw), train, test_rows, val_rows


def test_merge_rows_keeps_test_ids_and_offsets_val_ids_without_mutating_inputs():
    _, test_rows, val_rows = _toy()
    before = copy.deepcopy((test_rows, val_rows))
    rows = merged.merge_rows(test_rows, val_rows)
    assert (test_rows, val_rows) == before
    assert [r['eval_id'] for r in rows] == list(range(len(test_rows) + len(val_rows)))
    assert [r['sample_id'] for r in rows[:len(test_rows)]] == [r['sample_id'] for r in test_rows]
    assert rows[len(test_rows)]['sample_id'] == 'val-0' and rows[len(test_rows)]['eval_id'] == len(test_rows)
    assert len({r['sample_id'] for r in rows}) == len(rows)


def test_merge_rows_rejects_wrong_splits_and_gappy_ids():
    _, test_rows, val_rows = _toy()
    with pytest.raises(ValueError, match='split'):
        merged.merge_rows(val_rows, val_rows)
    gappy = copy.deepcopy(val_rows)
    gappy[3]['eval_id'] = 99
    with pytest.raises(ValueError, match='eval_id'):
        merged.merge_rows(test_rows, gappy)


def test_merged_test_part_is_identical_to_the_test_only_build():
    result, train, test_rows, _ = _build()
    alone = bes.build_eval_set(test_rows, train, _val(), excluded=EXCL)
    n, m = len(alone['id_map']), len(alone['mc_questions'])
    assert result['id_map'][:n] == alone['id_map']
    assert result['mc_questions'][:m] == alone['mc_questions']
    for scene, body in alone['test_eval'].items():
        assert result['test_eval'][scene] == body


def test_merged_val_part_uses_offset_eval_ids_and_counts_add_up():
    result, train, test_rows, val_rows = _build()
    alone_val = bes.build_eval_set(merged.merge_rows(test_rows, val_rows)[len(test_rows):], train, _val(), excluded=EXCL)
    alone_test = bes.build_eval_set(test_rows, train, _val(), excluded=EXCL)
    n = len(alone_test['id_map'])
    assert [m['sample_id'] for m in result['id_map'][n:]] == [m['sample_id'] for m in alone_val['id_map']]
    assert all(m['eval_id'] >= len(test_rows) for m in result['id_map'][n:])
    assert len(result['id_map']) == len(alone_test['id_map']) + len(alone_val['id_map'])
    assert len({m['official_id'] for m in result['id_map']}) == len(result['id_map'])
    expected = {k: alone_test['counts'].get(k, 0) + alone_val['counts'].get(k, 0)
                for k in set(alone_test['counts']) | set(alone_val['counts'])}
    assert result['counts'] == expected
    assert set(result['test_eval']) == {'s1', 'sv'}
    assert len(result['mc_questions']) == len(alone_test['mc_questions']) + len(alone_val['mc_questions'])


def test_merged_build_rejects_a_frame_present_in_both_splits():
    train, test_rows, _ = _toy()
    clash = _split_rows({'s1': train['s1']}, 'val')
    with pytest.raises(ValueError, match='both'):
        merged.build_merged(test_rows, clash, train, _val(), excluded=EXCL)


def test_merged_eval_set_round_trips_through_the_normal_writer_and_reader(tmp_path):
    result, *_ = _build()
    manifest = bes.write_eval_set(tmp_path, result, sources={'x': 'y'})
    loaded = bes.read_eval_set(tmp_path)
    assert loaded['manifest']['total'] == len(result['id_map']) == manifest['total']
    assert loaded['id_map'] == result['id_map']
    ids = [m['eval_id'] for m in loaded['id_map']]
    assert len(set(map(str, zip(ids, [m['sample_id'] for m in loaded['id_map']])))) == len(ids)


@pytest.mark.skipif(not (TRAIN.is_file() and VAL.is_file() and TEST.is_file() and VAL_ROWS.is_file()),
                    reason='real DriveLM/test/val files absent')
def test_real_merged_counts_and_test_part_equals_existing_data():
    load = lambda p: [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    result = merged.build_merged(load(TEST), load(VAL_ROWS), json.loads(TRAIN.read_text(encoding='utf-8')),
                                 json.loads(VAL.read_text(encoding='utf-8')))
    assert result['counts'] == merged.EXPECTED_COUNTS
    assert len(result['id_map']) == merged.EXPECTED_TOTAL and len(result['mc_questions']) == merged.EXPECTED_MC
    assert len(result['test_eval']) == len({k for k in result['test_eval']})
    assert sum(len(s['key_frames']) for s in result['test_eval'].values()) == merged.EXPECTED_FRAMES
    existing = bes.read_eval_set(DATA_DIR)
    n, m = len(existing['id_map']), len(existing['mc_questions'])
    assert result['id_map'][:n] == existing['id_map'] and result['mc_questions'][:m] == existing['mc_questions']
