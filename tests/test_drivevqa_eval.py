"""Tests for the standalone drivevqa_eval scorer (PTB language metrics + closed-answer ACC)."""
import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PINNED_TEST = os.environ.get('DRIVEVQA_TEST_JSONL', '')
needs_test_jsonl = pytest.mark.skipif(not PINNED_TEST or not Path(PINNED_TEST).is_file(),
                                      reason='set DRIVEVQA_TEST_JSONL to the pinned prepared test.jsonl')

TYPE_COUNTS = {'yes_no': 4882, 'future_state': 672, 'observed_status': 672, 'moving_status': 354,
               'traffic_signs_pair': 378, 'traffic_signal': 189, 'target_action': 189,
               'traffic_element_front': 189}


def _rows(q_a):
    return [dict(sample_id=f'test-{i}', eval_id=i, question=q, answer=a) for i, (q, a) in enumerate(q_a)]


# ---------------------------------------------------------------- build_key: template + type rules

def test_template_replaces_object_tags_only():
    from drivevqa_eval.build_key import question_template
    q = 'Are <c1,CAM_FRONT,100.5,200.0> and <c2,CAM_BACK_LEFT,-3.0,7> traffic signs?'
    assert question_template(q) == 'Are <OBJ> and <OBJ> traffic signs?'
    assert question_template('Is there any traffic element in the front view?') == \
        'Is there any traffic element in the front view?'


def test_yes_no_is_decided_per_template_from_ground_truth():
    from drivevqa_eval.build_key import assign_acc_types
    rows = _rows([('Are there moving cars to the front?', 'Yes.'),
                  ('Are there moving cars to the front?', 'No.'),
                  ('What is the status of the car?', 'Yes.'),     # same template has a free-text answer
                  ('What is the status of the car?', 'One car is parked.')])
    types = assign_acc_types(rows)
    assert types['test-0'] == types['test-1'] == 'yes_no'
    assert types['test-2'] is None and types['test-3'] is None


def test_named_templates_get_their_type_and_unknown_templates_get_none():
    from drivevqa_eval.build_key import assign_acc_types
    rows = _rows([('What is the future state of <c1,CAM_FRONT,1.0,2.0>?', 'Turn left.'),
                  ('What is the observed status of object <c1,CAM_FRONT,1.0,2.0>?', 'Moving.'),
                  ('What is the moving status of object <c1,CAM_FRONT,1.0,2.0>?', 'Going ahead.'),
                  ('Are <c1,CAM_FRONT,1.0,2.0> and <c2,CAM_BACK,3.0,4.0> traffic signs?', 'Both are traffic signs.'),
                  ('What is the traffic signal that the ego vehicle should pay attention to?', 'None.'),
                  ('What is the target action of the ego vehicle?', 'Go straight.'),
                  ('Is there any traffic element in the front view?', 'No, there are no traffic elements in the front view.'),
                  ('Predict the behavior of the ego vehicle.', 'The ego vehicle is going straight.')])
    got = [assign_acc_types(rows)[f'test-{i}'] for i in range(8)]
    assert got == ['future_state', 'observed_status', 'moving_status', 'traffic_signs_pair',
                   'traffic_signal', 'target_action', 'traffic_element_front', None]


def test_build_key_rows_keep_ids_question_reference_and_type():
    from drivevqa_eval.build_key import build_key_rows
    rows = _rows([('Are there moving cars to the front?', 'Yes.'), ('Describe the scene.', 'A road.')])
    key = build_key_rows(rows)
    assert key == [dict(sample_id='test-0', eval_id=0, question='Are there moving cars to the front?',
                        reference='Yes.', acc_type='yes_no'),
                   dict(sample_id='test-1', eval_id=1, question='Describe the scene.',
                        reference='A road.', acc_type=None)]


def test_build_key_rejects_non_dense_eval_ids_and_duplicate_samples():
    from drivevqa_eval.build_key import build_key_rows
    bad = _rows([('q1', 'a'), ('q2', 'b')])
    bad[1]['eval_id'] = 5
    with pytest.raises(ValueError, match='eval_id'):
        build_key_rows(bad)
    dup = _rows([('q1', 'a'), ('q2', 'b')])
    dup[1]['sample_id'] = 'test-0'
    with pytest.raises(ValueError, match='sample_id'):
        build_key_rows(dup)


# ---------------------------------------------------------------- build_key on the pinned test set

@pytest.fixture(scope='module')
def pinned_rows():
    return [json.loads(line) for line in Path(PINNED_TEST).open(encoding='utf-8') if line.strip()]


@needs_test_jsonl
def test_pinned_test_file_is_the_expected_revision():
    from drivevqa_eval.build_key import PREPARED_SHA256
    assert hashlib.sha256(Path(PINNED_TEST).read_bytes()).hexdigest() == PREPARED_SHA256


@needs_test_jsonl
def test_build_key_on_pinned_test_matches_agreed_counts(pinned_rows):
    from collections import Counter
    from drivevqa_eval.build_key import build_key_rows
    key = build_key_rows(pinned_rows)
    assert len(key) == 16817
    counts = Counter(r['acc_type'] for r in key if r['acc_type'])
    assert dict(counts) == TYPE_COUNTS
    assert sum(counts.values()) == 7525


@needs_test_jsonl
def test_shipped_key_equals_a_fresh_build(pinned_rows, tmp_path):
    from drivevqa_eval.build_key import build_key_files, DATA_DIR
    build_key_files(PINNED_TEST, tmp_path)
    for name in ('test_key.jsonl', 'manifest.json'):
        assert (tmp_path / name).read_bytes() == (DATA_DIR / name).read_bytes()


# ---------------------------------------------------------------- scoring: key, validation, ACC

import shutil

JAVA = shutil.which('java')
needs_java = pytest.mark.skipif(JAVA is None, reason='Java is required for PTB/METEOR')
PREDICTIONS = ROOT / 'json' / 'predictions.jsonl'
needs_predictions = pytest.mark.skipif(not PREDICTIONS.is_file(), reason='json/predictions.jsonl missing')


def mini_key():
    spec = [('Are there moving cars?', 'Yes.', 'yes_no'), ('Are there moving cars?', 'Yes.', 'yes_no'),
            ('Are there moving cars?', 'No.', 'yes_no'), ('Is there a sign?', 'No.', 'yes_no'),
            ('Is there a sign?', 'No.', 'yes_no'), ('What is the target action of the ego vehicle?', 'Go straight.', 'target_action'),
            ('What is the target action of the ego vehicle?', 'Turn left.', 'target_action'),
            ('Describe the scene.', 'A quiet road.', None)]
    return [dict(sample_id=f'test-{i}', eval_id=i, question=q, reference=a, acc_type=t)
            for i, (q, a, t) in enumerate(spec)]


def preds_for(key, answers):
    return [dict(sample_id=k['sample_id'], eval_id=k['eval_id'], question=k['question'],
                 reference=k['reference'], prediction=a) for k, a in zip(key, answers)]


GOOD = ['Yes.', 'No.', 'No.', 'No.', 'Yes.', 'Go straight.', 'Go straight.', 'A road.']


def test_load_key_verifies_manifest_sha(tmp_path):
    from drivevqa_eval.score import load_key
    from drivevqa_eval.build_key import DATA_DIR
    assert len(load_key()) == 16817
    shutil.copy(DATA_DIR / 'manifest.json', tmp_path / 'manifest.json')
    text = (DATA_DIR / 'test_key.jsonl').read_text(encoding='utf-8')
    (tmp_path / 'test_key.jsonl').write_text(text.replace('Yes.', 'Yes!', 1), encoding='utf-8', newline='\n')
    with pytest.raises(ValueError, match='modified'):
        load_key(tmp_path)


def test_validate_accepts_complete_rows_and_returns_predictions_by_id():
    from drivevqa_eval.score import validate_rows
    key = mini_key()
    got = validate_rows(preds_for(key, GOOD), key)
    assert got['test-5'] == 'Go straight.' and len(got) == 8


@pytest.mark.parametrize('mutate, message', [
    (lambda rows: rows[:-1], 'missing'),
    (lambda rows: rows + [dict(rows[0], sample_id='test-99')], 'unknown'),
    (lambda rows: rows[:-1] + [dict(rows[0])], 'duplicate'),
    (lambda rows: [dict(rows[0], quota=3)] + rows[1:], 'quota'),
    (lambda rows: [dict(rows[0], question='other?')] + rows[1:], 'question'),
    (lambda rows: [dict(rows[0], reference='Nope.')] + rows[1:], 'reference'),
    (lambda rows: [dict(rows[0], eval_id=5)] + rows[1:], 'eval_id'),
    (lambda rows: [dict(rows[0], prediction=None)] + rows[1:], 'string'),
    (lambda rows: [{k: v for k, v in rows[0].items() if k != 'prediction'}] + rows[1:], 'prediction'),
])
def test_validate_rejects_bad_rows(mutate, message):
    from drivevqa_eval.score import validate_rows
    key = mini_key()
    with pytest.raises(ValueError, match=message):
        validate_rows(mutate(preds_for(key, GOOD)), key)


def test_validate_accepts_rows_with_only_sample_id_and_prediction():
    from drivevqa_eval.score import validate_rows
    key = mini_key()
    rows = [dict(sample_id=k['sample_id'], prediction=a) for k, a in zip(key, GOOD)]
    assert validate_rows(rows, key)['test-0'] == 'Yes.'


def test_score_rows_rejects_other_counts_with_the_shipped_key():
    from drivevqa_eval.score import score_rows
    with pytest.raises(ValueError, match='16817'):
        score_rows([dict(sample_id='test-0', prediction='Yes.')], expected_count=1)


def test_score_acc_matches_hand_computation():
    from drivevqa_eval.score import score_acc
    key = mini_key()
    acc = score_acc(key, {k['sample_id']: a for k, a in zip(key, GOOD)})
    # yes_no: preds Yes,No,No,No,Yes vs Yes,Yes,No,No,No -> correct at 0,2,3 = 3/5
    assert (acc['yes_no']['correct'], acc['yes_no']['count']) == (3, 5)
    # majority per template: 'Are there moving cars?' -> Yes (2 of 3), 'Is there a sign?' -> No (2 of 2) => 4/5
    assert acc['yes_no']['majority_baseline'] == pytest.approx(4 / 5)
    # target_action: only Go straight right; two templates share one question string -> majority = 1 of 2
    assert (acc['by_type']['target_action']['correct'], acc['by_type']['target_action']['count']) == (1, 2)
    assert acc['by_type']['target_action']['majority_baseline'] == pytest.approx(1 / 2)
    assert (acc['labels']['correct'], acc['labels']['count']) == (1, 2)
    assert (acc['overall']['correct'], acc['overall']['count']) == (4, 7)
    assert acc['overall']['acc'] == pytest.approx(4 / 7)
    assert acc['overall']['majority_baseline'] == pytest.approx(5 / 7)
    assert set(acc['by_type']) == {'yes_no', 'target_action'}


def test_score_acc_is_exact_string_match_only():
    from drivevqa_eval.score import score_acc
    key = mini_key()[:3]
    acc = score_acc(key, {'test-0': 'yes.', 'test-1': 'Yes', 'test-2': 'No. '})
    assert acc['overall']['correct'] == 0


@needs_predictions
def test_shipped_key_matches_existing_prediction_files_question_and_reference():
    from drivevqa_eval.score import load_key
    key = {k['sample_id']: k for k in load_key()}
    rows = [json.loads(line) for line in PREDICTIONS.open(encoding='utf-8')]
    assert len(rows) == 16817
    for row in rows:
        k = key[row['sample_id']]
        assert (k['eval_id'], k['question'], k['reference']) == (row['eval_id'], row['question'], row['reference'])


@needs_predictions
def test_acc_on_existing_predictions_reproduces_measured_value():
    from drivevqa_eval.score import load_key, score_acc
    rows = [json.loads(line) for line in PREDICTIONS.open(encoding='utf-8')]
    acc = score_acc(load_key(), {r['sample_id']: r['prediction'] for r in rows})
    assert acc['overall']['count'] == 7525
    assert round(acc['overall']['acc'], 4) == 0.8367
    assert {t: v['count'] for t, v in acc['by_type'].items()} == TYPE_COUNTS
    assert acc['yes_no']['count'] == 4882 and acc['labels']['count'] == 2643


# ---------------------------------------------------------------- scoring: language metrics (Java)

def _real_pairs(n):
    rows = [json.loads(line) for _, line in zip(range(n * 40), PREDICTIONS.open(encoding='utf-8'))][::40][:n]
    return {r['eval_id']: r['reference'] for r in rows}, {r['eval_id']: r['prediction'] for r in rows}


@needs_java
@needs_predictions
def test_language_metrics_equal_the_real_cocoevalcap_evaluate(monkeypatch):
    import pycocoevalcap.eval as cocoeval
    from drivevqa_eval.score import language_metrics, METRICS
    refs, hyps = _real_pairs(300)

    class FakeSpice:                    # SPICE is the only scorer we deliberately skip
        def compute_score(self, gts, res):
            return 0.0, [0.0] * len(gts)

        def method(self):
            return 'SPICE'

    class FakeCoco:
        def __init__(self, texts):
            self.imgToAnns = {k: [dict(image_id=k, caption=v)] for k, v in texts.items()}

        def getImgIds(self):
            return list(self.imgToAnns)

    monkeypatch.setattr(cocoeval, 'Spice', FakeSpice)
    evaluator = cocoeval.COCOEvalCap(FakeCoco(refs), FakeCoco(hyps))
    evaluator.evaluate()
    expected = {'BLEU-1': evaluator.eval['Bleu_1'], 'BLEU-2': evaluator.eval['Bleu_2'],
                'BLEU-3': evaluator.eval['Bleu_3'], 'BLEU-4': evaluator.eval['Bleu_4'],
                'METEOR': evaluator.eval['METEOR'], 'ROUGE-L': evaluator.eval['ROUGE_L'],
                'CIDEr': evaluator.eval['CIDEr']}
    got = language_metrics(refs, hyps)
    assert tuple(got) == METRICS
    for name in METRICS:
        assert got[name] == pytest.approx(expected[name], abs=1e-12), name


@needs_java
@pytest.mark.parametrize('char', ['\r', '\n', '\x0b', '\x0c', '\x1c', '\x85', '\u2028', '\u2029', '\t', '\xa0'])
def test_odd_whitespace_never_shifts_the_following_sentences(char):
    from drivevqa_eval.score import _tokenize
    texts = {0: 'a red car.', 1: f'The truck{char}is parked, yes!', 2: 'third one here', 3: 'fourth.'}
    got = _tokenize(texts)
    assert got[2] == ['third one here'] and got[3] == ['fourth']
    assert got[1] == _tokenize({0: 'The truck is parked, yes!'})[0]


@needs_java
def test_empty_predictions_stay_aligned_and_are_scored():
    from drivevqa_eval.score import _tokenize, language_metrics
    got = _tokenize({0: 'red car.', 1: '', 2: 'blue bus.', 3: ''})
    assert got[1] == [''] and got[2] == ['blue bus'] and got[3] == ['']
    scores = language_metrics({0: 'red car.', 1: 'green tree.', 2: 'blue bus.'},
                              {0: 'red car.', 1: '', 2: 'blue ||| bus.'})
    assert all(0.0 <= v for v in scores.values())


def test_misaligned_tokenizer_output_is_an_error(monkeypatch):
    import pycocoevalcap.tokenizer.ptbtokenizer as ptb
    from drivevqa_eval.score import _tokenize

    class Short:
        def tokenize(self, payload):
            return {k: v for k, v in list(payload.items())[:-1]}

    monkeypatch.setattr(ptb, 'PTBTokenizer', Short)
    with pytest.raises(ValueError, match='aligned'):
        _tokenize({0: 'a', 1: 'b'})


@needs_java
def test_score_rows_end_to_end_on_a_tiny_key():
    from drivevqa_eval.score import score_rows, METRICS
    key = mini_key()
    result = score_rows(preds_for(key, GOOD), expected_count=8, key=key)
    assert tuple(result['metrics']) == METRICS and tuple(result['metrics_display']) == METRICS
    assert result['metrics_display']['CIDEr'] == pytest.approx(round(result['metrics']['CIDEr'] / 10, 6))
    assert result['metrics_display']['BLEU-4'] == pytest.approx(round(result['metrics']['BLEU-4'], 6))
    assert result['acc']['overall']['count'] == 7
    assert result['diagnostics'] == dict(prediction_count=8, empty_prediction_count=0)
    identity = result['scoring_identity']
    assert identity['pycocoevalcap_version'] == '1.2' and len(identity['test_key_sha256']) == 64
    assert 'meteor/meteor-1.5.jar' in identity['file_sha256']


@needs_java
@needs_predictions
@pytest.mark.skipif(not os.environ.get('DRIVEVQA_FULL'), reason='set DRIVEVQA_FULL=1 for the full 16,817-row run')
def test_cli_full_run_on_existing_predictions(tmp_path):
    import time
    from drivevqa_eval.score import main
    out = tmp_path / 'metrics.json'
    started = time.perf_counter()
    assert main(['--predictions', str(PREDICTIONS), '--output', str(out)]) == 0
    print('full run seconds', round(time.perf_counter() - started, 1))
    result = json.loads(out.read_text(encoding='utf-8'))
    assert result['diagnostics']['prediction_count'] == 16817
    assert round(result['acc']['overall']['acc'], 4) == 0.8367
    print(json.dumps(dict(display=result['metrics_display'], acc=result['acc']['overall']), indent=1))
