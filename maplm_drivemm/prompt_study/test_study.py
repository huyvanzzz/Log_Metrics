"""Offline tests. None of these calls need a GPU, credentials, model weights or network."""
import json
from dataclasses import replace

import pytest

from ..data import Frame, Question, QUESTION_TYPES, VIEWS
from . import IMAGE_ORDER, PREFIX, VARIANTS, build_question, build_prompt, order_views
from .scoring import read_predictions, match_answer, score


def example():
    questions = tuple(Question(kind, 'Question?', ('6', '7', '8') if kind == 'LAN' else ('No.', 'Road.'), 0)
                      for kind in QUESTION_TYPES)
    return Frame('FR1', tuple(f'folder/{name}' for name in VIEWS), questions)


def test_order_and_prompt_differences():
    original = example()
    frame = order_views(original)
    assert frame.images == original.images[-1:] + original.images[:3]
    assert tuple(p.split('/')[-1] for p in frame.images) == IMAGE_ORDER
    for question in frame.questions:
        assert VARIANTS == ('P1',)
        prompt = build_prompt(question, 'P1')
        expected = PREFIX + question.text
        if question.kind != 'LAN':
            expected += '\nYour potential choice is: ' + ' '.join(
                f'({i}) {s}' for i, s in enumerate(question.options, 1))
        assert prompt == expected and prompt.count('<image>') == 4
    assert build_question('Original?', [], ' lan ', 'P1') == 'Original?'
    assert build_question('Original?', ['b', 'a'], ' scn ', 'P1').endswith('(1) b (2) a')
    with pytest.raises(ValueError):
        build_question('Q', [], 'LAN', 'P2')
    with pytest.raises(ValueError):
        build_question('Q', [], 'LAN', 'P3')


@pytest.mark.parametrize('text,expected', [
    ('10', (2, 'exact', 10)),
    ('There are 10 lanes.', (2, 'fallback', 10)),
    ('1 lane, 1.', (1, 'fallback', 1)),
    ('18', (None, 'no_match', 18)),
    ('1.5 lanes', (None, 'no_match', None)),
    ('1 or 10', (None, 'ambiguous', None)),
    ('1 or 18', (None, 'ambiguous', None)),
])
def test_lanes(text, expected):
    assert match_answer(text, ('0', '1', '10'), 'LAN') == expected


@pytest.mark.parametrize('text,index,method', [
    ('  NORMAL  ROAD! ', 1, 'exact'),
    ('It is a road.', 0, 'fallback'),
    ('It is a normal road.', None, 'ambiguous'),
    ('Roadside', None, 'no_match'),
    ('Road or normal road', None, 'ambiguous'),
    ('(2)', None, 'no_match'),
])
def test_text(text, index, method):
    assert match_answer(text, ('Road.', 'Normal road.'), QUESTION_TYPES[0])[:2] == (index, method)


def test_scores_and_coverage(tmp_path):
    frames = [example()]
    records = {i: dict(eval_id=i, sample_id='FR1/' + q.kind, prediction='6 or 8' if q.kind == 'LAN' else 'No.',
                       new_tokens=i + 1, finished=True) for i, q in enumerate(frames[0].questions)}
    report = score(frames, records, tmp_path)
    values = report['metrics_percent']
    assert (values['QNS'], values['FRM'], values['AVG']) == (75, 0, 37.5)
    assert report['matching_by_type']['LAN']['ambiguous']['count'] == 1
    with pytest.raises(ValueError):
        score(frames, {0: records[0]}, tmp_path)
    raw = tmp_path / 'raw.jsonl'
    raw.write_text((json.dumps(records[0]) + '\n') * 2)
    with pytest.raises(ValueError):
        read_predictions(raw)


def test_single_generation_and_offline_rescore(tmp_path, monkeypatch, capsys):
    from . import __main__ as worker
    frame = example()
    paths = tuple(str(tmp_path / name) for name in IMAGE_ORDER)
    for i, path in enumerate(paths):
        (tmp_path / IMAGE_ORDER[i]).write_text(str(i))
    frames = [replace(frame, images=paths)]
    output = tmp_path / 'full'
    calls = []

    def fake_infer(args, frames, prompts, files, directory, config, done):
        calls.append(prompts)
        assert args.batch_size == 4 and args.max_new_tokens == 48 and len(files) == 4
        records = [dict(eval_id=i, sample_id=key, prediction='6' if key.endswith('/LAN') else 'No.',
                        new_tokens=2, finished=True) for i, key in enumerate(config['sample_ids'])]
        worker.store.commit(directory, config, 0, records, 4)

    monkeypatch.setattr(worker, 'infer', fake_infer)
    worker.infer_variant(output, frames, 'P1', tmp_path, tmp_path)
    worker.infer_variant(output, frames, 'P1', tmp_path, tmp_path)
    assert len(calls) == 1
    rows = read_predictions(output / 'predictions.jsonl')
    assert [row['prompt'] for row in rows.values()] == calls[0]
    assert all(row['matching_type'] == 'exact' and row['correct'] for row in rows.values())
    replay = score(frames, rows, tmp_path / 'rerun')
    assert replay['metrics_percent']['AVG'] == 100
    with pytest.raises(ValueError):
        worker.infer_variant(output, frames, 'P0', tmp_path, tmp_path)
