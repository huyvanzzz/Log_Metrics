"""CPU tests for internvl_drivelm_official_eval.val_test_run (val+test generation, cache, attention, merge)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from internvl_benchmark.cache import frame_key
from internvl_drivelm_official_eval import val_test_run as run
from internvl_drivelm_val.data import IMG_END_TOKEN_ID, IMG_TOKEN_ID, LAYERS, VISUAL

REPO = Path(__file__).resolve().parent.parent
ROWS_FILE = Path(os.environ.get('VAL_TEST_JSONL', REPO / 'internvl_drivelm_official_eval/data_val_test/val_test.jsonl'))
PREDICTIONS_FILE = Path(os.environ.get('PLAIN_PREDICTIONS_JSONL', REPO / 'json/predictions.jsonl'))
CAMS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
FRAME_SHAPE = (6, 256, 2048)


def _cams(tag):
    return {c: f'data/nuscenes/samples/{c}/{tag}_{c}.jpg' for c in CAMS}


def _row(i, split, frame, *, mc=False, category='prediction', plain_q=None):
    return {
        'question': (plain_q or f'Q{i}?') + (' Please select the correct answer from the following options: A. x B. y' if mc else ''),
        'answer': 'B' if mc else f'A{i}',
        'camera_paths': _cams(frame),
        'sample_id': f'{split}-{i}',
        'eval_id': i,
        'split': split,
        'official_id': f'scene_{frame}_{i}',
        'category': 'behavior' if (mc and i % 2) else category,
        'tag': [0] if mc else [1],
        'mc': mc,
    }


def _toy_rows():
    """4 frames: t0, t1 test; v0, v1 val. test: plain+mc, val: plain+mc."""
    rows, i = [], 0
    for split, frames in (('test', ('t0', 't1')), ('val', ('v0', 'v1'))):
        for frame in frames:
            for k in range(5):
                rows.append(_row(i, split, frame, mc=(k == 4)))
                i += 1
    return rows


def _reused_predictions(rows):
    return [{'sample_id': r['sample_id'], 'eval_id': r['eval_id'], 'question': r['question'], 'reference': r['answer'],
             'prediction': f'old-{r["sample_id"]}', 'stop_reason': 'eos'} for r in rows if r['split'] == 'test' and not r['mc']]


class FakeConv:
    roles = ('user', 'assistant')

    def __init__(self):
        self.msgs = []

    def append_message(self, role, msg):
        self.msgs.append((role, msg))

    def get_prompt(self):
        return self.msgs[0][1] + '\nASSISTANT:'


class FakeTokenizer:
    def convert_tokens_to_ids(self, tok):
        return {'<IMG_CONTEXT>': IMG_TOKEN_ID, '</img>': IMG_END_TOKEN_ID}[tok]

    def __call__(self, prompt, add_special_tokens=True, truncation=False):
        ids, i = [1], 0
        while i < len(prompt):
            if prompt.startswith('<IMG_CONTEXT>', i):
                ids.append(IMG_TOKEN_ID)
                i += len('<IMG_CONTEXT>')
            elif prompt.startswith('</img>', i):
                ids.append(IMG_END_TOKEN_ID)
                i += len('</img>')
            elif prompt.startswith('<img>', i):
                ids.append(92544)
                i += len('<img>')
            else:
                ids.append(100 + (ord(prompt[i]) % 50))
                i += 1
        return {'input_ids': ids}


# ---------- frames / smoke / split ----------

def test_unique_frames_follow_first_appearance_and_use_frame_key():
    rows = _toy_rows()
    frames = run.unique_frames(rows)
    assert [f['key'] for f in frames] == [frame_key(_cams(t)) for t in ('t0', 't1', 'v0', 'v1')]
    assert frames[0]['paths'] == [_cams('t0')[c] for c in CAMS]
    assert [f['split'] for f in frames] == ['test', 'test', 'val', 'val']


def test_select_smoke_frames_takes_frames_from_both_splits_and_all_their_rows():
    rows = _toy_rows()
    picked = run.select_smoke_frames(rows, 2)
    assert {r['split'] for r in picked} == {'test', 'val'}
    assert len(run.unique_frames(picked)) == 2
    keys = {frame_key(r['camera_paths']) for r in picked}
    assert len(picked) == sum(frame_key(r['camera_paths']) in keys for r in rows)
    with pytest.raises(ValueError):
        run.select_smoke_frames(rows, 1)


def test_split_rows_generates_val_and_every_mc_and_reuses_test_plain():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=0)
    generate = {r['official_id'] for r in parts['generate']}
    reuse = {r['official_id'] for r in parts['reuse']}
    assert generate == {r['official_id'] for r in rows if r['split'] == 'val' or r['mc']}
    assert reuse == {r['official_id'] for r in rows if r['split'] == 'test' and not r['mc']}
    assert generate.isdisjoint(reuse) and generate | reuse == {r['official_id'] for r in rows}
    assert parts['check'] == []


def test_split_rows_check_subset_is_seeded_test_plain_and_also_generated():
    rows = _toy_rows()
    a = run.split_rows(rows, check_count=3, seed=7)
    b = run.split_rows(rows, check_count=3, seed=7)
    assert [r['official_id'] for r in a['check']] == [r['official_id'] for r in b['check']]
    assert len(a['check']) == 3
    reuse = {r['official_id'] for r in a['reuse']}
    generate = {r['official_id'] for r in a['generate']}
    assert all(r['official_id'] in reuse and r['official_id'] in generate for r in a['check'])
    assert all(r['split'] == 'test' and not r['mc'] for r in a['check'])
    base = run.split_rows(rows, check_count=0)
    assert len(a['generate']) == len(base['generate']) + 3
    assert len(a['reuse']) == len(base['reuse'])
    assert len(run.split_rows(rows, check_count=999)['check']) == len(base['reuse'])


# ---------- cache ----------

def _frame_array(value):
    return np.full(FRAME_SHAPE, value, dtype=np.float16)


def test_assemble_eval_cache_copies_source_frames_and_builds_only_missing(tmp_path: Path):
    rows = _toy_rows()
    frames = run.unique_frames(rows)
    source = np.stack([_frame_array(10), _frame_array(11), _frame_array(99)])
    source_index = {frames[1]['key']: 0, frames[0]['key']: 1, 'unrelated-frame': 2}
    resolved, extracted = [], []

    def resolve(paths_list):
        resolved.extend(paths_list)
        return [[f'/abs/{p}' for p in paths] for paths in paths_list]

    def extractor(paths):
        extracted.append(paths)
        return _frame_array(20 + len(extracted))

    out = run.assemble_eval_cache(frames, tmp_path / 'cache', source=(source, source_index),
                                  resolve_images=resolve, model_dir='unused', extractor_fn=extractor)
    assert out == tmp_path / 'cache'
    assert resolved == [frames[2]['paths'], frames[3]['paths']]
    assert [p[0] for p in extracted] == [f'/abs/{frames[2]["paths"][0]}', f'/abs/{frames[3]["paths"][0]}']
    arr = np.load(out / 'projected.npy')
    assert arr.shape == (4, *FRAME_SHAPE) and arr.dtype == np.float16
    assert [float(arr[i, 0, 0, 0]) for i in range(4)] == [11.0, 10.0, 21.0, 22.0]
    index = json.loads((out / 'index.json').read_text(encoding='utf-8'))
    assert index == {f['key']: i for i, f in enumerate(frames)}
    meta = json.loads((out / 'cache_meta.json').read_text(encoding='utf-8'))
    assert meta['complete'] is True and meta['num_frames'] == 4 and meta['from_source'] == 2 and meta['newly_extracted'] == 2
    assert meta['frame_names'][0] == [Path(p).name for p in frames[0]['paths']]

    def forbid(*_a, **_k):
        raise AssertionError('complete cache must be reused')

    assert run.assemble_eval_cache(frames, out, source=None, resolve_images=forbid, model_dir='unused', extractor_fn=forbid) == out


def test_assemble_eval_cache_without_source_extracts_everything(tmp_path: Path):
    frames = run.unique_frames(_toy_rows())
    out = run.assemble_eval_cache(frames, tmp_path / 'c', source=None, model_dir='unused',
                                  resolve_images=lambda pl: [list(p) for p in pl],
                                  extractor_fn=lambda paths: _frame_array(3))
    assert np.load(out / 'projected.npy').shape[0] == 4
    assert json.loads((out / 'cache_meta.json').read_text())['from_source'] == 0


def test_assemble_eval_cache_rejects_wrong_source_shape(tmp_path: Path):
    frames = run.unique_frames(_toy_rows())
    bad = np.zeros((1, 6, 256, 1024), dtype=np.float16)
    with pytest.raises(ValueError, match='shape'):
        run.assemble_eval_cache(frames, tmp_path / 'c', source=(bad, {frames[0]['key']: 0}), model_dir='unused',
                                resolve_images=lambda pl: [list(p) for p in pl], extractor_fn=lambda p: _frame_array(1))


# ---------- tokenisation / run directory ----------

def _prepared(rows, cache_dir=None):
    frames = run.unique_frames(rows)
    index = {f['key']: i for i, f in enumerate(frames)}
    return run.make_run_rows(rows, index, 'unused', tokenizer=FakeTokenizer(), conv_factory=FakeConv), index


def test_make_run_rows_maps_ids_questions_and_feature_index():
    rows = _toy_rows()
    prepared, index = _prepared(rows)
    assert len(prepared) == len(rows)
    for src, dst in zip(rows, prepared):
        assert dst['id'] == src['official_id'] and dst['eval_id'] == src['eval_id']
        assert dst['raw_question'] == src['question'] and dst['question'] == src['question']
        assert dst['feature_index'] == index[frame_key(src['camera_paths'])]
        assert len(dst['image_positions']) == VISUAL and dst['prior_pos'] < dst['prompt_length']
        assert dst['sample_id'] == src['sample_id'] and dst['mc'] == src['mc'] and dst['split'] == src['split']


def test_make_run_rows_rejects_frame_missing_from_cache():
    rows = _toy_rows()
    with pytest.raises(ValueError, match='missing from the cache'):
        run.make_run_rows(rows, {}, 'unused', tokenizer=FakeTokenizer(), conv_factory=FakeConv)


def test_run_directory_is_consumable_by_the_existing_val_pipeline(tmp_path: Path):
    from internvl_benchmark.store import read_jsonl
    from internvl_drivelm_val.runtime import run_val_benchmark
    from internvl_drivelm_val.worker import execute_val_config

    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=2, seed=1)
    prepared, index = _prepared(rows)
    by_id = {r['id']: r for r in prepared}
    gen = [by_id[r['official_id']] for r in parts['generate']]
    root = tmp_path / 'run'
    run.write_run_dir(root, gen, model_dir='/m', cache_dir=tmp_path / 'cache', num_frames=len(index),
                      batch_size_full=2, num_gpus=2)
    run_json = json.loads((root / 'run.json').read_text(encoding='utf-8'))
    assert run_json['configs'] == ['Full_1536'] and run_json['count'] == len(gen) and 'k' in run_json
    assert [r['id'] for r in read_jsonl(root / 'inputs.jsonl')] == [r['id'] for r in gen]

    projected = np.zeros((len(index), *FRAME_SHAPE), dtype=np.float16)

    def fake_generate(model, tokenizer, batch, projected_batch, *, topk):
        assert not topk
        return [dict(prediction=f'gen-{r["id"]}', generated_length=2, stop_reason='eos') for r in batch]

    execute_val_config(root, config_name='Full_1536', batch_size=2, rows=read_jsonl(root / 'inputs.jsonl'),
                       selection=None, model=None, tokenizer=None, projected_arr=projected, attempt='t',
                       generate_fn=fake_generate)
    report = run_val_benchmark(root, configs_to_run=['Full_1536'])
    assert Path(report['outputs']['Full_1536']).is_file()
    generated = run.collect_generated(root)
    assert set(generated) == {r['id'] for r in gen}
    assert all(v['answer'] == 'gen-' + k and v['stop_reason'] == 'eos' for k, v in generated.items())


def test_all_rows_work_with_the_existing_attention_builder(tmp_path: Path):
    from internvl_drivelm_val.attention import build_or_load_val_attention

    rows = _toy_rows()
    prepared, _ = _prepared(rows)

    def collector(batch_rows, cache_dir):
        base = np.array([[r['feature_index']] for r in batch_rows], dtype=np.float32)
        return np.broadcast_to(base[:, :, None] + np.zeros((1, LAYERS, VISUAL), np.float32), (len(batch_rows), LAYERS, VISUAL)), \
            np.ones((len(batch_rows), LAYERS, VISUAL), np.float32)

    out = build_or_load_val_attention(tmp_path / 'attn', prepared, tmp_path, '/m', batch_size=3, collector_fn=collector)
    attention = np.load(out / 'attention.npy', mmap_mode='r')
    assert attention.shape == (len(rows), LAYERS, VISUAL)
    samples = [json.loads(l) for l in (out / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [s['id'] for s in samples] == [r['official_id'] for r in rows]


# ---------- merge / comparison / statistics ----------

def _generated_for(rows, parts):
    return {r['official_id']: dict(answer=f'gen-{r["official_id"]}', stop_reason='eos', generated_length=3)
            for r in parts['generate']}


def test_merge_predictions_takes_test_plain_from_file_and_everything_else_from_generation():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=2, seed=1)
    reused = run.index_reused_predictions(_reused_predictions(rows))
    out = run.merge_predictions(rows, reused, _generated_for(rows, parts))
    assert [o['id'] for o in out] == [r['official_id'] for r in rows]
    for o, r in zip(out, rows):
        assert set(o) == {'id', 'question', 'gt_answer', 'answer'}
        assert o['question'] == r['question'] and o['gt_answer'] == r['answer']
        if r['split'] == 'test' and not r['mc']:
            assert o['answer'] == 'old-' + r['sample_id']
        else:
            assert o['answer'] == 'gen-' + r['official_id']


def test_merge_predictions_rejects_a_missing_generated_answer():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=0)
    generated = _generated_for(rows, parts)
    generated.pop(parts['generate'][0]['official_id'])
    with pytest.raises(ValueError, match='no generated answer'):
        run.merge_predictions(rows, run.index_reused_predictions(_reused_predictions(rows)), generated)


def test_merge_predictions_rejects_missing_reused_prediction():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=0)
    reused = run.index_reused_predictions(_reused_predictions(rows)[1:])
    with pytest.raises(ValueError, match='no reused prediction'):
        run.merge_predictions(rows, reused, _generated_for(rows, parts))


@pytest.mark.parametrize('field,value,message', [('question', 'changed?', 'question differs'), ('reference', 'other', 'reference differs')])
def test_merge_predictions_rejects_reused_row_that_does_not_match_the_eval_row(field, value, message):
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=0)
    preds = _reused_predictions(rows)
    preds[0][field] = value
    with pytest.raises(ValueError, match=message):
        run.merge_predictions(rows, run.index_reused_predictions(preds), _generated_for(rows, parts))


def test_reused_predictions_with_a_quota_field_or_duplicate_ids_are_rejected():
    preds = _reused_predictions(_toy_rows())
    with pytest.raises(ValueError, match='quota'):
        run.index_reused_predictions([dict(preds[0], quota=3)] + preds[1:])
    with pytest.raises(ValueError, match='Duplicate'):
        run.index_reused_predictions(preds + [preds[0]])


def test_compare_check_reports_identical_rate_and_examples():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=4, seed=3)
    reused = run.index_reused_predictions(_reused_predictions(rows))
    generated = _generated_for(rows, parts)
    for i, r in enumerate(parts['check']):
        generated[r['official_id']]['answer'] = reused[r['sample_id']]['prediction'] if i < 3 else 'different'
    result = run.compare_check(parts['check'], reused, generated)
    assert result['count'] == 4 and result['identical'] == 3 and result['identical_rate'] == 0.75
    assert len(result['differences']) == 1 and result['differences'][0]['generated'] == 'different'
    assert run.compare_check([], reused, generated)['identical_rate'] is None


def test_mc_stats_per_kind_counts_letters_and_exact_matches():
    rows = _toy_rows()
    mc_rows = [r for r in rows if r['mc']]
    generated = {r['official_id']: dict(answer='B') for r in mc_rows[:2]}
    generated.update({r['official_id']: dict(answer='C. text') for r in mc_rows[2:]})
    stats = run.mc_stats(rows, generated)
    assert stats['count'] == len(mc_rows)
    assert stats['exact_letter'] == 2 and stats['correct'] == 2
    assert set(stats['by_kind']) <= {'moving_status', 'behavior'}
    assert sum(v['count'] for v in stats['by_kind'].values()) == len(mc_rows)


def test_generation_report_counts_stop_reasons_and_provenance():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=2, seed=1)
    generated = _generated_for(rows, parts)
    generated[parts['generate'][0]['official_id']]['stop_reason'] = 'length'
    report = run.generation_report(rows, parts, generated, adapter='repo@abc', rows_source='huyvanzzz/prepared_data@def',
                                   reused_file='predictions.jsonl', check=run.compare_check(parts['check'], run.index_reused_predictions(_reused_predictions(rows)), generated))
    assert report['rows'] == len(rows) and report['generated'] == len(parts['generate']) and report['reused'] == len(parts['reuse'])
    assert report['stop_length'] == 1 and report['adapter'] == 'repo@abc' and report['rows_source'] == 'huyvanzzz/prepared_data@def'
    assert 'NOT' in report['note'] or 'not' in report['note']


# ---------- generate everything (no reused predictions) ----------

def test_split_rows_without_reuse_generates_every_row_and_has_no_check():
    rows = _toy_rows()
    parts = run.split_rows(rows, check_count=50, reuse_test_plain=False)
    assert [r['official_id'] for r in parts['generate']] == [r['official_id'] for r in rows]
    assert parts['reuse'] == [] and parts['check'] == []


def test_merge_predictions_without_reuse_takes_every_answer_from_generation():
    rows = _toy_rows()
    parts = run.split_rows(rows, reuse_test_plain=False)
    generated = _generated_for(rows, parts)
    out = run.merge_predictions(rows, None, generated)
    assert [o['answer'] for o in out] == ['gen-' + r['official_id'] for r in rows]
    generated.pop(rows[0]['official_id'])
    with pytest.raises(ValueError, match='no generated answer'):
        run.merge_predictions(rows, None, generated)


def test_generation_report_without_reuse_says_everything_was_generated():
    rows = _toy_rows()
    parts = run.split_rows(rows, reuse_test_plain=False)
    generated = _generated_for(rows, parts)
    report = run.generation_report(rows, parts, generated, adapter='repo@abc', rows_source='src@def', reused_file=None,
                                   check=run.compare_check([], {}, generated))
    assert report['reused'] == 0 and report['reused_file'] is None and report['generated'] == len(rows)
    assert 'NOT recorded' not in report['note'] and 'generated' in report['note']


# ---------- real data ----------

@pytest.mark.skipif(not ROWS_FILE.is_file(), reason='val_test.jsonl not available')
def test_real_rows_have_the_expected_counts_and_split_sizes():
    rows = run.load_rows(ROWS_FILE)
    assert len(rows) == 10531 and sum(r['mc'] for r in rows) == 1222
    assert len(run.unique_frames(rows)) == 399
    parts = run.split_rows(rows, check_count=200, seed=0)
    assert len(parts['reuse']) == 4339
    assert len(parts['generate']) == 6192 + 200
    assert len(parts['check']) == 200
    everything = run.split_rows(rows, reuse_test_plain=False)
    assert len(everything['generate']) == 10531 and everything['reuse'] == []
    kinds = run.mc_stats(rows, {r['official_id']: dict(answer='A') for r in rows if r['mc']})['by_kind']
    assert sum(v['count'] for v in kinds.values()) == 1222 and set(kinds) == {'moving_status', 'behavior'}
    assert kinds['behavior']['count'] == sum(r['category'] == 'behavior' for r in rows)


@pytest.mark.skipif(not (ROWS_FILE.is_file() and PREDICTIONS_FILE.is_file()), reason='rows or predictions file not available')
def test_real_reused_predictions_match_every_test_plain_row():
    rows = run.load_rows(ROWS_FILE)
    parts = run.split_rows(rows, check_count=0)
    predictions = [json.loads(l) for l in PREDICTIONS_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
    reused = run.index_reused_predictions(predictions)
    generated = {r['official_id']: dict(answer='A') for r in parts['generate']}
    out = run.merge_predictions(rows, reused, generated)
    assert len(out) == 10531 and len({o['id'] for o in out}) == 10531


def test_notebook_is_valid_python_and_has_no_personal_data():
    path = REPO / 'notebooks/kaggle_internvl_drivelm_val_test_eval.ipynb'
    if not path.is_file():
        pytest.skip('notebook not written yet')
    import ast
    nb = json.loads(path.read_text(encoding='utf-8'))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for src in code:
        ast.parse(src)
    text = path.read_text(encoding='utf-8')
    for banned in ('vanhuy', '@gmail', 'sk-', 'OPENAI_API_KEY ='):
        assert banned not in text
    assert 'Full_1536' in text and 'SMOKE_FRAMES' in text and 'REUSED_PLAIN_PATH' in text and 'REUSE_TEST_PLAIN' in text
