from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from internvl_drivelm_official_eval import build_eval_set as bes
from internvl_drivelm_official_eval import build_merged_eval_set as merged
from internvl_drivelm_official_eval import build_rows_file as rowsmod
from internvl_drivelm_official_eval.config import DATA_DIR, MC_SUFFIX
from test_drivelm_official_eval_merged import _build

SIX_KEYS = ['question', 'answer', 'camera_paths', 'sample_id', 'eval_id', 'split']
TRAIN = Path(os.environ.get('DRIVELM_TRAIN_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_train_nus.json'))
VAL = Path(os.environ.get('DRIVELM_VAL_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_val_nus_q_only.json'))
TEST = Path(os.environ.get('PREPARED_TEST_JSONL', ''))
VAL_ROWS = Path(os.environ.get('PREPARED_VAL_JSONL', ''))


def _toy_rows():
    result, _, test_rows, val_rows = _build()
    return result, merged.merge_rows(test_rows, val_rows)


def test_rows_follow_id_map_order_and_start_with_the_six_test_jsonl_keys():
    result, source = _toy_rows()
    rows = rowsmod.build_rows(result['id_map'], source)
    assert len(rows) == len(result['id_map'])
    assert [r['official_id'] for r in rows] == [m['official_id'] for m in result['id_map']]
    assert all(list(r)[:6] == SIX_KEYS for r in rows)
    assert all(isinstance(r['eval_id'], int) for r in rows)


def test_plain_rows_keep_the_source_question_and_answer_unchanged():
    result, source = _toy_rows()
    by_sample = {r['sample_id']: r for r in source}
    rows = rowsmod.build_rows(result['id_map'], source)
    plain = [r for r in rows if not r['mc']]
    assert plain
    for r in plain:
        src = by_sample[r['sample_id']]
        assert (r['question'], r['answer']) == (src['question'], src['answer'])


def test_multiple_choice_rows_carry_the_official_question_with_options_and_the_letter_answer():
    result, source = _toy_rows()
    rows = rowsmod.build_rows(result['id_map'], source)
    mc = [r for r in rows if r['mc']]
    assert mc
    for r in mc:
        assert MC_SUFFIX in r['question']
        assert r['answer'] in {'A', 'B', 'C', 'D'}


def test_camera_paths_split_and_eval_id_come_from_the_source_row():
    result, source = _toy_rows()
    by_sample = {r['sample_id']: r for r in source}
    for r in rowsmod.build_rows(result['id_map'], source):
        src = by_sample[r['sample_id']]
        assert r['camera_paths'] == src['camera_paths']
        assert (r['split'], r['eval_id']) == (src['split'], src['eval_id'])


def test_official_ids_and_sample_ids_are_unique():
    result, source = _toy_rows()
    rows = rowsmod.build_rows(result['id_map'], source)
    assert len({r['official_id'] for r in rows}) == len(rows)
    assert len({r['sample_id'] for r in rows}) == len(rows)


def test_missing_source_row_is_an_error():
    result, source = _toy_rows()
    with pytest.raises(ValueError, match='sample_id'):
        rowsmod.build_rows(result['id_map'], source[1:])


def test_source_row_with_a_different_eval_id_is_an_error():
    result, source = _toy_rows()
    source = [dict(r) for r in source]
    source[0]['eval_id'] = source[0]['eval_id'] + 1000
    with pytest.raises(ValueError, match='eval_id'):
        rowsmod.build_rows(result['id_map'], source)


def test_write_and_read_round_trip_uses_lf_and_keeps_unicode(tmp_path):
    result, source = _toy_rows()
    rows = rowsmod.build_rows(result['id_map'], source)
    rows[0] = dict(rows[0], question=rows[0]['question'] + ' ' + 'é')
    path = tmp_path / 'rows.jsonl'
    rowsmod.write_rows(path, rows)
    data = path.read_bytes()
    assert b'\r' not in data and 'é'.encode('utf-8') in data
    assert rowsmod.read_rows(path) == rows


@pytest.mark.skipif(not (TRAIN.is_file() and VAL.is_file() and TEST.is_file() and VAL_ROWS.is_file()),
                    reason='real DriveLM/test/val files absent')
def test_real_rows_cover_the_merged_set_and_match_test_jsonl_for_plain_questions():
    load = lambda p: [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    test_rows, val_rows = load(TEST), load(VAL_ROWS)
    existing = bes.read_eval_set(DATA_DIR.parent / 'data_val_test')
    source = merged.merge_rows(test_rows, val_rows)
    rows = rowsmod.build_rows(existing['id_map'], source)
    assert len(rows) == merged.EXPECTED_TOTAL
    assert sum(r['mc'] for r in rows) == merged.EXPECTED_MC
    by_sample = {r['sample_id']: r for r in source}
    assert all(r['question'] == by_sample[r['sample_id']]['question'] for r in rows if not r['mc'])
    assert {r['split'] for r in rows} == {'test', 'val'}
