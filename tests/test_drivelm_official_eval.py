from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from internvl_drivelm_official_eval import build_eval_set as bes
from internvl_drivelm_official_eval import predictions as preds
from internvl_drivelm_official_eval import mc_generate as mcg
from internvl_drivelm_official_eval.config import (
    EXPECTED_COUNTS, EXPECTED_MC, EXPECTED_TOTAL, UPSTREAM_GPT_EVAL_SHA256, VENDOR_DIR, VENDOR_SHA256,
)

MOVING = ['Going ahead.', 'Turn right.', 'Turn left.', 'Stopped.', 'Back up.', 'Reverse parking.', 'Drive backward.']
BEHAVIOR_A = 'The ego vehicle is going straight. The ego vehicle is driving slowly.'
HAS_LANG = importlib.util.find_spec('language_evaluation') is not None and importlib.util.find_spec('openai') is not None
TRAIN = Path(os.environ.get('DRIVELM_TRAIN_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_train_nus.json'))
VAL = Path(os.environ.get('DRIVELM_VAL_JSON', 'D:/AD/Repo_code/Cola_VLA/v1_1_val_nus_q_only.json'))
TEST = Path(os.environ.get('PREPARED_TEST_JSONL', ''))


def _qa(q, a):
    return {'Q': q, 'A': a, 'C': None, 'con_up': None, 'con_down': None, 'cluster': None, 'layer': None}


def _paths(front):
    return {cam: f'../nuscenes/samples/{cam}/{front}_{cam}.jpg' for cam in
            ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')}


def _frame(front, obj='<c1,CAM_BACK,100.0,200.0>'):
    return {'image_paths': _paths(front), 'key_object_infos': {},
            'QA': {'perception': [_qa('What are objects to the front right of the ego car?', 'A car.'),
                                  _qa('What are the important objects in the current scene? Those objects will be considered.',
                                      f'There is a car {obj}.'),
                                  _qa(f'What is the moving status of object {obj}?', 'Going ahead.'),
                                  _qa('Is there anything unusual?', 'No.')],
                   'prediction': [_qa(f'Would {obj} be in the moving direction of the ego vehicle?', 'No.'),
                                  _qa(f'Would {obj} be in the moving direction of the ego vehicle?', 'No.'),
                                  _qa('What object should the ego vehicle notice first?', f'Firstly notice {obj}.')],
                   'planning': [_qa(f'What actions could the ego vehicle take based on {obj}? Why?', 'Keep going.')],
                   'behavior': [_qa('Predict the behavior of the ego vehicle.', BEHAVIOR_A)]}}


def _val():
    obj = '<c2,CAM_FRONT,1.0,2.0>'
    qa = lambda q, t: dict(_qa(q, ''), tag=[t])
    frame = {'image_paths': _paths('v'), 'QA': {
        'perception': [qa('What are the important objects in the current scene? Those objects will be considered.', 2),
                       qa('What are objects to the front right of the ego car?', 2),
                       qa(f'What is the moving status of object {obj}? Please select the correct answer from the following options: A. x B. y C. z D. w', 0)],
        'prediction': [qa(f'Would {obj} be in the moving direction of the ego vehicle?', 0),
                       qa('What object should the ego vehicle notice first?', 3)],
        'planning': [qa(f'What actions could the ego vehicle take based on {obj}? Why?', 1)],
        'behavior': [qa('Predict the behavior of the ego vehicle. Please select the correct answer from the following options: A. a B. b C. c D. d', 0)]}}
    return {'vs': {'key_frames': {'vf': frame}}}


def _rows(train):
    rows = []
    for sid, scene in train.items():
        for fid, frame in scene['key_frames'].items():
            cams = {k: 'data/' + v[3:] for k, v in frame['image_paths'].items()}
            camera_paths = {'Front': cams['CAM_FRONT'], 'Front-Left': cams['CAM_FRONT_LEFT'],
                            'Front-Right': cams['CAM_FRONT_RIGHT'], 'Back': cams['CAM_BACK'],
                            'Back-Left': cams['CAM_BACK_LEFT'], 'Back-Right': cams['CAM_BACK_RIGHT']}
            for cat in reversed(bes.CATEGORIES):  # test order differs from train order on purpose
                for q in frame['QA'][cat]:
                    rows.append({'question': q['Q'], 'answer': q['A'], 'camera_paths': camera_paths})
    for i, r in enumerate(rows):
        r.update(sample_id=f'test-{i}', eval_id=i, split='test')
    return rows


def _toy():
    train = {'s1': {'key_frames': {'f1': _frame('A'), 'f2': _frame('B')}},
             'other': {'key_frames': {'f9': _frame('Z')}}}
    rows = [r for r in _rows(train) if 'Z_' not in r['camera_paths']['Front']]
    for i, r in enumerate(rows):
        r.update(sample_id=f'test-{i}', eval_id=i)
    return train, rows


EXCL = (('perception', 'What are objects to the front right of the ego car?'),)


def _build(**kw):
    train, rows = _toy()
    return bes.build_eval_set(rows, train, _val(), excluded=EXCL, **kw), rows


def test_template_strips_objects_and_options():
    q = 'Will <c1,CAM_BACK,1.5,2.0> move to <c2,CAM_FRONT,3.25,4.0>? Please select the correct answer from the following options: A. x'
    assert bes.question_template(q) == 'Will <OBJ> move to <OBJ>?'


def test_build_selects_val_templates_and_tags_in_train_order():
    result, _ = _build()
    frame = result['test_eval']['s1']['key_frames']['f1']['QA']
    assert [q['tag'] for q in frame['perception']] == [[2], [0]]
    assert frame['perception'][0]['Q'].startswith('What are the important objects')
    assert [q['tag'] for q in frame['prediction']] == [[0], [0], [3]]
    assert frame['planning'][0]['tag'] == [1]
    assert 'other' not in result['test_eval']
    assert result['counts'] == {'perception/2': 2, 'perception/0': 2, 'prediction/0': 4, 'prediction/3': 2, 'planning/1': 2, 'behavior/0': 2}


def test_ids_follow_official_enumeration_and_map_rows():
    result, rows = _build()
    ids = [m['official_id'] for m in result['id_map'] if m['official_id'].startswith('s1_f1_')]
    assert ids == [f's1_f1_{i}' for i in range(7)]
    by_id = {m['official_id']: m for m in result['id_map']}
    assert rows[by_id['s1_f1_0']['eval_id']]['question'].startswith('What are the important objects')
    # duplicate Q/A rows map to distinct QA indices (bijection)
    dup = [by_id['s1_f1_2']['eval_id'], by_id['s1_f1_3']['eval_id']]
    assert len(set(dup)) == 2


def test_multiple_choice_uses_official_rules_and_is_seeded():
    a, _ = _build(seed=7)
    b, _ = _build(seed=7)
    assert a['test_eval'] == b['test_eval']
    mc = a['mc_questions']
    assert [m['kind'] for m in mc] == ['moving_status', 'behavior', 'moving_status', 'behavior']
    for m in mc:
        assert ' Please select the correct answer from the following options: A. ' in m['question']
        assert m['answer'] in 'ABCD' and len(m['answer']) == 1
        options = dict(re.findall(r'([ABCD])\. (.*?)(?= [ABCD]\. |$)', m['question'].split('options: ')[1]))
        assert sorted(options) == ['A', 'B', 'C', 'D']
        assert options[m['answer']] == ('Going ahead.' if m['kind'] == 'moving_status' else BEHAVIOR_A)
        assert all(v in MOVING for v in options.values()) or m['kind'] == 'behavior'


def test_multiple_choice_matches_direct_convert_data_call():
    import random
    result, _ = _build(seed=3)
    module = bes.load_convert_data()
    random.seed(3)
    first = module.rule_based1('What is the moving status of object <c1,CAM_BACK,100.0,200.0>?', 'Going ahead.')
    assert result['test_eval']['s1']['key_frames']['f1']['QA']['perception'][1]['Q'] == first['Q']
    assert result['test_eval']['s1']['key_frames']['f1']['QA']['perception'][1]['A'] == first['A']


def test_build_rejects_missing_or_extra_rows():
    train, rows = _toy()
    with pytest.raises(ValueError, match='not matched'):
        bes.build_eval_set(rows[:-1], train, _val(), excluded=EXCL)
    extra = copy.deepcopy(rows) + [dict(rows[0], question='New?', eval_id=len(rows), sample_id='x')]
    with pytest.raises(ValueError, match='not matched'):
        bes.build_eval_set(extra, train, _val(), excluded=EXCL)


def test_build_rejects_first_question_not_important_objects():
    train, rows = _toy()
    with pytest.raises(ValueError, match='first question'):
        bes.build_eval_set(rows, train, _val(), excluded=())


def test_write_and_reload_eval_set(tmp_path):
    result, _ = _build()
    manifest = bes.write_eval_set(tmp_path, result)
    assert json.loads((tmp_path / 'test_eval.json').read_text(encoding='utf-8')) == result['test_eval']
    assert manifest['files']['test_eval.json'] == hashlib.sha256((tmp_path / 'test_eval.json').read_bytes()).hexdigest()
    loaded = bes.read_eval_set(tmp_path)
    assert loaded['id_map'] == result['id_map'] and loaded['mc_questions'] == result['mc_questions']
    (tmp_path / 'id_map.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum'):
        bes.read_eval_set(tmp_path)


def test_eval_set_checksum_ignores_line_ending_conversion(tmp_path):
    """git autocrlf turns CRLF into LF between a Windows build and a Linux (Kaggle) read."""
    result, _ = _build()
    bes.write_eval_set(tmp_path, result)
    for name in bes.FILES + ('manifest.json',):
        raw = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    bes.read_eval_set(tmp_path)
    for name in bes.FILES + ('manifest.json',):
        (tmp_path / name).write_bytes((tmp_path / name).read_bytes().replace(b'\r\n', b'\n'))
    bes.read_eval_set(tmp_path)


def test_eval_set_files_are_written_with_lf(tmp_path):
    result, _ = _build()
    bes.write_eval_set(tmp_path, result)
    for name in bes.FILES + ('manifest.json',):
        assert b'\r' not in (tmp_path / name).read_bytes()


def test_vendor_check_ignores_line_ending_conversion(tmp_path, monkeypatch):
    from internvl_drivelm_official_eval import score
    import shutil
    copy = tmp_path / 'drivelm'
    shutil.copytree(VENDOR_DIR, copy)
    for name in VENDOR_SHA256:
        raw = (copy / name).read_bytes()
        (copy / name).write_bytes(raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    monkeypatch.setattr(score, 'VENDOR_DIR', copy)
    score.verify_vendor()


def _pred_rows(rows, fn=lambda r: r['answer']):
    return [dict(eval_id=r['eval_id'], sample_id=r['sample_id'], question=r['question'], reference=r['answer'],
                 prediction=fn(r), stop_reason='eos', generated_length=3) for r in rows]


def test_build_output_merges_plain_and_mc_answers():
    result, rows = _build()
    plain = preds.validate_predictions(_pred_rows(rows), rows)
    mc = [dict(official_id=m['official_id'], answer=m['answer']) for m in result['mc_questions']]
    out = preds.build_output(result['id_map'], plain, mc)
    by_id = {o['id']: o for o in out}
    assert len(out) == len(result['id_map'])
    assert by_id['s1_f1_1']['answer'] in 'ABCD' and by_id['s1_f1_1']['gt_answer'] == by_id['s1_f1_1']['answer']
    assert by_id['s1_f1_0']['answer'].startswith('There is a car')
    assert set(by_id['s1_f1_1']) == {'id', 'question', 'gt_answer', 'answer'}


def test_build_output_requires_every_mc_answer():
    result, rows = _build()
    plain = preds.validate_predictions(_pred_rows(rows), rows)
    with pytest.raises(ValueError, match='multiple-choice'):
        preds.build_output(result['id_map'], plain, [])


@pytest.mark.parametrize('text, letter', [
    ('C. The ego vehicle is going straight.', 'C'), ('B. Going ahead.', 'B'), ('D', 'D'), ('A.', 'A'),
    ('Going ahead.', None), ('The answer is C.', None), ('c. Going ahead.', None), ('AB. x', None), ('', None),
])
def test_extract_letter_only_takes_a_leading_option_letter(text, letter):
    assert preds.extract_letter(text) == letter


def test_build_output_with_letter_extraction_keeps_raw_answer_and_leaves_others():
    result, rows = _build()
    plain = preds.validate_predictions(_pred_rows(rows), rows)
    mc = [dict(official_id=m['official_id'], answer=f"{m['answer']}. some option text") for m in result['mc_questions']]
    mc[0]['answer'] = 'free text without letter'
    strict = preds.build_output(result['id_map'], plain, mc)
    letters = preds.build_output(result['id_map'], plain, mc, extract_letters=True)
    by_strict = {o['id']: o for o in strict}
    first, second = result['mc_questions'][0], result['mc_questions'][1]
    assert by_strict[second['official_id']]['answer'].endswith('some option text')
    assert all('raw_answer' not in o for o in strict)
    by_letter = {o['id']: o for o in letters}
    assert by_letter[second['official_id']]['answer'] == second['answer']
    assert by_letter[second['official_id']]['raw_answer'] == f"{second['answer']}. some option text"
    assert by_letter[first['official_id']]['answer'] == 'free text without letter'  # not extractable: unchanged
    plain_id = next(m['official_id'] for m in result['id_map'] if not m['mc'])
    assert by_letter[plain_id]['answer'] == by_strict[plain_id]['answer'] and 'raw_answer' not in by_letter[plain_id]


@pytest.mark.skipif(not HAS_LANG, reason='language_evaluation/openai not installed')
def test_report_marks_letter_extraction_as_not_official():
    from internvl_drivelm_official_eval import report, score
    import tempfile
    result, rows = _build()
    plain = preds.validate_predictions(_pred_rows(rows), rows)
    mc = [dict(official_id=m['official_id'], answer=f"{m['answer']}. text") for m in result['mc_questions']]
    out = preds.build_output(result['id_map'], plain, mc, extract_letters=True)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'o.json').write_text(json.dumps(out), encoding='utf-8')
        (Path(d) / 't.json').write_text(json.dumps(result['test_eval']), encoding='utf-8')
        res = score.run_official(Path(d) / 'o.json', Path(d) / 't.json', gpt_stub='50')
    rep = report.build_report(res, result['test_eval'], out, result['id_map'])
    assert rep['accuracy_split']['multiple_choice']['accuracy'] == 1.0
    assert rep['mc_letter_extraction'] is True
    assert 'NOT official' in report.to_markdown(rep)


def test_predictions_with_reference_length_quota_are_refused():
    _, rows = _build()
    bad = _pred_rows(rows)
    bad[0]['quota'] = 4
    with pytest.raises(preds.QuotaPredictionsError):
        preds.validate_predictions(bad, rows)


def test_predictions_must_match_test_rows():
    _, rows = _build()
    bad = _pred_rows(rows)
    bad[1]['question'] = 'changed'
    with pytest.raises(ValueError, match='question'):
        preds.validate_predictions(bad, rows)
    with pytest.raises(ValueError, match='count'):
        preds.validate_predictions(_pred_rows(rows)[:-1], rows)


def test_merged_artifact_must_match_resolved_adapter_commit():
    commit = 'a' * 40
    ok = {'identity': {'adapter': {'repo': 'u/r', 'revision': commit}}}
    mcg.check_adapter_commit(ok, 'u/r', commit)
    with pytest.raises(ValueError, match='adapter'):
        mcg.check_adapter_commit({'identity': {'adapter': {'repo': 'u/r', 'revision': 'b' * 40}}}, 'u/r', commit)
    with pytest.raises(ValueError, match='adapter'):
        mcg.check_adapter_commit({'identity': {'adapter': {'repo': 'other/r', 'revision': commit}}}, 'u/r', commit)
    with pytest.raises(ValueError, match='adapter'):
        mcg.check_adapter_commit({}, 'u/r', commit)


def test_pilot_selection_is_balanced_and_deterministic():
    mc = [dict(official_id=f'x_{i}', kind='moving_status' if i % 3 else 'behavior') for i in range(90)]
    a = mcg.select_pilot(mc, 10, seed=1)
    assert a == mcg.select_pilot(mc, 10, seed=1)
    assert [m['kind'] for m in a].count('behavior') == 5 and len(a) == 10
    assert [m['official_id'] for m in a] == [m['official_id'] for m in mc if m in a]  # original order kept


def test_pilot_summary_counts_exact_letters():
    mc = [dict(official_id='a', answer='B', kind='behavior', question='q'),
          dict(official_id='b', answer='C', kind='moving_status', question='q'),
          dict(official_id='c', answer='A', kind='moving_status', question='q')]
    out = [dict(official_id='a', answer='B'), dict(official_id='b', answer='Turn left.'), dict(official_id='c', answer='B')]
    s = mcg.pilot_summary(out, mc)
    assert s['count'] == 3 and s['exact_letter'] == 2 and s['correct'] == 1
    assert s['by_kind']['moving_status'] == {'count': 2, 'exact_letter': 1, 'correct': 0}


def test_prepare_mc_rows_tokenizes_native_prompt():
    class Tok:
        def __call__(self, text, add_special_tokens=True, truncation=False):
            return {'input_ids': [1] + [92546] * text.count('<IMG_CONTEXT>') + [9]}
    rows = [dict(official_id='a', question='Q? Please select', camera_paths={'Front': 'p'})]
    prompts = []
    out = mcg.prepare_mc_rows(rows, Tok(), lambda q: prompts.append(q) or ('<IMG_CONTEXT>' * 1536 + q),
                              {'K': 0}, frame_key=lambda paths: 'K')
    assert prompts == ['Q? Please select']
    assert out[0]['feature_index'] == 0 and len(out[0]['image_positions']) == 1536


def test_vendor_files_are_pinned_and_gpt_eval_differs_only_in_api_key():
    for name, digest in VENDOR_SHA256.items():
        assert bes.text_sha256(VENDOR_DIR / name) == digest
    ours = (VENDOR_DIR / 'gpt_eval.py').read_text(encoding='utf-8').splitlines()
    assert ours[12] == '        self.client = OpenAI(api_key=__import__("os").environ["OPENAI_API_KEY"])'
    upstream = list(ours)
    upstream[12] = '        self.client = OpenAI(api_key="you need to use your own openai key for evaluation on your local machine")'
    data = ('\n'.join(upstream) + '\n').encode('utf-8')
    assert hashlib.sha256(data).hexdigest() == UPSTREAM_GPT_EVAL_SHA256


@pytest.mark.skipif(not HAS_LANG, reason='language_evaluation/openai not installed')
def test_official_demo_parity_with_gpt_stub():
    from internvl_drivelm_official_eval import score
    demo = VENDOR_DIR / 'demo'
    res = score.run_official(demo / 'output.json', demo / 'test_eval.json', gpt_stub='50')
    # Values from running DriveLM's unmodified evaluation.py on its own demo files (GPT stubbed to 50).
    assert res['accuracy'] == 0.0 and res['chatgpt'] == 50.0 and res['match'] == 25.0
    assert res['language']['val/Bleu_1'] == pytest.approx(0.19878472222204968, abs=1e-15)
    assert res['language']['val/CIDEr'] == pytest.approx(0.0017230094120258114, abs=1e-15)
    assert res['final_score'] == pytest.approx(0.2674510414781805, abs=1e-15)
    assert res['gpt'] == 'stub:50'


@pytest.mark.skipif(not HAS_LANG, reason='language_evaluation/openai not installed')
def test_counted_ids_follow_graph_filter():
    from internvl_drivelm_official_eval import score
    demo = VENDOR_DIR / 'demo'
    test_eval = json.loads((demo / 'test_eval.json').read_text(encoding='utf-8'))
    output = json.loads((demo / 'output.json').read_text(encoding='utf-8'))
    counted = score.counted_ids(test_eval, output)
    res = score.run_official(demo / 'output.json', demo / 'test_eval.json', gpt_stub='50')
    assert len(counted[0]) == res['counts']['accuracy']
    assert len(counted[2]) == res['counts']['language']


@pytest.mark.skipif(not HAS_LANG, reason='language_evaluation/openai not installed')
def test_report_splits_accuracy_and_marks_stub():
    from internvl_drivelm_official_eval import report, score
    result, rows = _build()
    plain = preds.validate_predictions(_pred_rows(rows), rows)
    mc = [dict(official_id=m['official_id'], answer='A') for m in result['mc_questions']]
    output = preds.build_output(result['id_map'], plain, mc)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'o.json').write_text(json.dumps(output), encoding='utf-8')
        (Path(d) / 't.json').write_text(json.dumps(result['test_eval']), encoding='utf-8')
        res = score.run_official(Path(d) / 'o.json', Path(d) / 't.json', gpt_stub='50')
    rep = report.build_report(res, result['test_eval'], output, result['id_map'])
    split = rep['accuracy_split']
    assert split['multiple_choice']['count'] + split['yes_no_and_other']['count'] == res['counts']['accuracy']
    assert split['yes_no_and_other']['accuracy'] == 1.0
    assert 'NOT an official score' in report.to_markdown(rep)


@pytest.mark.skipif(not (TRAIN.is_file() and VAL.is_file() and TEST.is_file()), reason='real DriveLM/test files absent')
def test_real_eval_set_counts():
    rows = [json.loads(l) for l in TEST.read_text(encoding='utf-8').splitlines()]
    result = bes.build_eval_set(rows, json.loads(TRAIN.read_text(encoding='utf-8')), json.loads(VAL.read_text(encoding='utf-8')))
    assert result['counts'] == EXPECTED_COUNTS
    assert len(result['id_map']) == EXPECTED_TOTAL and len(result['mc_questions']) == EXPECTED_MC
