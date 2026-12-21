"""Turn repo prediction files into DriveLM output.json (id, question, gt_answer, answer)."""
import json
import re
from pathlib import Path

_LEADING_LETTER = re.compile(r'^([ABCD])(?:\.(?:\s|$)|$)')


class QuotaPredictionsError(ValueError):
    """Predictions were generated with a reference-length quota; ask the user before scoring them."""


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def validate_predictions(predictions, test_rows):
    """Return {eval_id: prediction text} after checking the file covers the test split row by row."""
    if len(predictions) != len(test_rows):
        raise ValueError(f'Prediction count {len(predictions)} != test count {len(test_rows)}')
    if any('quota' in p for p in predictions):
        raise QuotaPredictionsError(
            'Predictions carry a "quota" field: they were cut at the reference answer length '
            '(internvl_benchmark.adapter.generate_batch). This uses GT information and differs from '
            'natural-EOS generation; do not score them officially without the user deciding.')
    out = {}
    for pred, row in zip(sorted(predictions, key=lambda p: int(p['eval_id'])), test_rows):
        if int(pred['eval_id']) != int(row['eval_id']) or pred.get('sample_id', row['sample_id']) != row['sample_id']:
            raise ValueError(f'Prediction ids do not match test row {row["eval_id"]}')
        if pred['question'] != row['question']:
            raise ValueError(f'Prediction question differs from test row {row["eval_id"]}')
        if 'reference' in pred and pred['reference'] != row['answer']:
            raise ValueError(f'Prediction reference differs from test row {row["eval_id"]}')
        out[int(row['eval_id'])] = str(pred['prediction'])
    return out


def extract_letter(answer):
    """Leading option letter of 'C. option text' (or a bare 'C'); None when the answer does not start with one."""
    match = _LEADING_LETTER.match(str(answer))
    return match.group(1) if match else None


def build_output(id_map, plain_by_eval_id, mc_predictions, *, extract_letters=False):
    """Answers for plain questions come from the original-question run; multiple-choice answers from the MC run.

    extract_letters=True is NOT the official protocol: multiple-choice answers are reduced to their leading
    letter (raw text kept under 'raw_answer'); answers without a leading letter are left unchanged.
    """
    mc = {}
    for row in mc_predictions:
        if row['official_id'] in mc:
            raise ValueError(f'Duplicate multiple-choice prediction {row["official_id"]}')
        mc[row['official_id']] = str(row['answer'])
    needed = {m['official_id'] for m in id_map if m['mc']}
    if set(mc) != needed:
        raise ValueError(f'multiple-choice predictions cover {len(set(mc) & needed)}/{len(needed)} ids '
                         f'and include {len(set(mc) - needed)} unknown ids')
    output = []
    for m in id_map:
        answer = mc[m['official_id']] if m['mc'] else plain_by_eval_id[int(m['eval_id'])]
        row = dict(id=m['official_id'], question=m['question'], gt_answer=m['answer'], answer=answer)
        if extract_letters and m['mc'] and extract_letter(answer) is not None:
            row.update(answer=extract_letter(answer), raw_answer=answer)
        output.append(row)
    return output


def main(argv=None):
    import argparse
    from .build_eval_set import read_eval_set
    parser = argparse.ArgumentParser(description='Build DriveLM output.json from repo predictions.')
    parser.add_argument('--eval-set', required=True, help='directory written by build_eval_set')
    parser.add_argument('--test-jsonl', required=True)
    parser.add_argument('--predictions', required=True, help='natural-EOS predictions jsonl for the 16,817 test rows')
    parser.add_argument('--mc-predictions', required=True, help='mc_predictions.jsonl from mc_generate (all MC ids)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--extract-letters', action='store_true',
                        help='NOT official: reduce multiple-choice answers to their leading letter')
    args = parser.parse_args(argv)
    eval_set = read_eval_set(args.eval_set)
    plain = validate_predictions(read_jsonl(args.predictions), read_jsonl(args.test_jsonl))
    output = build_output(eval_set['id_map'], plain, read_jsonl(args.mc_predictions), extract_letters=args.extract_letters)
    Path(args.output).write_text(json.dumps(output, indent=4, ensure_ascii=False), encoding='utf-8')
    print(f'wrote {len(output)} answers to {args.output}')


if __name__ == '__main__':
    main()
