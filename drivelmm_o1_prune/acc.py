"""Offline ACC: MVPruner's compute_mcq_score (drivelmm_o1/judge_prompt.py:210-219, verbatim) on EVERY MCQ question.

Unlike drivelmm_o1.judge (judge.py:351-359) and MVPruner's evaluation_script.py (312-315, 393), no MCQ row is dropped because a
GPT call failed: ACC needs no API call. MCQ = id suffix 2, 3, 4, 5, 8 (2,391 questions). An answer with none of MVPruner's
markers is scored on its whole text (extract_final_answer returns it unchanged); such rows are counted in `no_marker`.
"""
from pathlib import Path

from drivelmm_o1.judge import read_predictions
from drivelmm_o1.judge_prompt import compute_mcq_score, extract_final_answer

RULE = 'MVPruner compute_mcq_score (drivelmm_o1/judge_prompt.py) on every MCQ question; no row dropped'


def accuracy(run_dir, samples, partial=False):
    answers = read_predictions(run_dir)
    mcq = [s for s in samples if s['is_mcq']]
    missing = [s['id'] for s in mcq if s['id'] not in answers]
    if missing and not partial:
        raise ValueError(f'{len(missing)} MCQ questions missing from {Path(run_dir) / "predictions.jsonl"}, e.g. {missing[:3]}')
    per_qtype, correct, no_marker = {}, 0, 0
    for sample in mcq:
        if sample['id'] not in answers:
            continue
        answer = answers[sample['id']]
        score = compute_mcq_score(sample['id'], sample['final_answer'], answer)
        if score not in (0, 1):
            raise ValueError(f'{sample["id"]} is not scored as an MCQ question by compute_mcq_score')
        marker_less = extract_final_answer(answer) == answer
        bucket = per_qtype.setdefault(str(sample['qtype']), dict(n=0, correct=0, no_marker=0))
        bucket['n'] += 1
        bucket['correct'] += score
        bucket['no_marker'] += int(marker_less)
        correct += score
        no_marker += int(marker_less)
    scored = sum(b['n'] for b in per_qtype.values())
    for bucket in per_qtype.values():
        bucket['accuracy'] = bucket['correct'] / bucket['n']
    return dict(run_dir=str(run_dir), rule=RULE, complete=not missing, mcq_total=len(mcq), mcq_scored=scored, missing=len(missing),
                correct=correct, accuracy=correct / scored if scored else None, no_marker=no_marker,
                per_qtype=dict(sorted(per_qtype.items())))
