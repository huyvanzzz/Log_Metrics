import sys

import pytest

from drivelmm_o1 import scoring


def test_marker_and_option_extraction():
    assert scoring.split_final_answer('Reasoning Steps: x. Final Answer: E) Go') == (True, ': E) Go')
    assert scoring.split_final_answer('final answer: B) y')[0] is True            # case-insensitive
    assert scoring.split_final_answer('Reasoning only. The Answer is E) maybe') == (False, '')   # bare "Answer" is not a marker
    assert scoring.extract_option(': E) Go') == 'E'
    assert scoring.extract_option('None of the options') == 'F'
    assert scoring.extract_option('no option here') == 'none'


def test_mcq_no_marker_is_wrong_and_marker_is_right():
    gt = 'E) Change lane to left.'
    assert scoring.score_mcq('Steps...\nFinal Answer: E) Change lane to left.', gt) == 1
    assert scoring.score_mcq('Steps...\nFinal Answer: D) Change lane to right.', gt) == 0
    assert scoring.score_mcq('E) Change lane to left.', gt) == 0      # right letter, but no Final Answer marker -> 0
    assert scoring.score_mcq('Final Answer: ', gt) == 0


def _samples():
    return [dict(id='a_1', qtype=2, is_mcq=True, final_answer='A) x'), dict(id='b_1', qtype=3, is_mcq=True, final_answer='B) y'),
            dict(id='c_1', qtype=1, is_mcq=False, final_answer='the car is ahead of the ego vehicle'),
            dict(id='d_1', qtype=1, is_mcq=False, final_answer='a pedestrian stands on the road'),
            dict(id='e_1', qtype=6, is_mcq=False, final_answer='three cars are parked')]


def test_score_predictions_counts_missing_markers_and_empty_hypotheses():
    predictions = {'a_1': 'Final Answer: A) x', 'b_1': 'B) y without marker', 'c_1': 'Final Answer: the car is ahead of the ego vehicle',
                   'd_1': 'no marker at all', 'e_1': 'Final Answer: three cars'}
    report = scoring.score_predictions(predictions, _samples())
    assert report['counts'] == dict(samples=5, mcq=2, open=3, mcq_no_marker=1, open_no_marker=1, empty_prediction=0)
    assert report['mcq_accuracy'] == 0.5
    scores = report['open_coco_direct']
    assert 0 < scores['BLEU-1'] < 1 and 0 < scores['ROUGE-L'] < 1 and scores['METEOR'] > 0
    assert report['open_by_type']['1']['no_marker'] == 1


def test_all_empty_hypotheses_score_zero_without_crashing():
    scores = scoring.coco_scores(['a red car', 'a blue bus'], ['', ''])
    assert all(v == pytest.approx(0, abs=1e-6) for v in scores.values())


def test_missing_prediction_is_an_error():
    with pytest.raises(ValueError, match='no prediction'):
        scoring.score_predictions({}, _samples())


FAKE_METEOR = r'''
import sys
print("OpenJDK 64-Bit Server VM warning: made-up banner on stdout", flush=True)        # what the JVM can print before the protocol starts
stats = "7.0 7.0 2.0 2.0 5.0 5.0 2.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 7.0 7.0"
for line in sys.stdin:
    line = line.rstrip("\n")
    if line.startswith("SCORE"):
        print(stats, flush=True)
    elif line.startswith("EVAL"):
        n = len(line.split(" ||| ")) - 1
        for i in range(n):
            print(f"0.{i + 5}", flush=True)
        print("0.42", flush=True)
        break
'''


def test_meteor_survives_stray_output_lines(tmp_path, capsys):
    fake = tmp_path / 'fake_meteor.py'
    fake.write_text(FAKE_METEOR, encoding='utf-8')
    identity = dict(meteor_jar=str(tmp_path / 'meteor-1.5.jar'), java_path='unused', command=[sys.executable, str(fake)])
    gts = {0: ['a red car'], 1: ['a blue bus']}
    res = {0: ['a red car'], 1: ['a blue bus']}
    assert scoring._meteor(gts, res, identity) == pytest.approx(0.42)
    assert 'ignoring a non-protocol output line' in capsys.readouterr().err
