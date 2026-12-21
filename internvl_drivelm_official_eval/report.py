"""Readable report: official numbers plus which questions the official graph filter actually scored."""
import json
from collections import Counter
from pathlib import Path

DEVIATIONS = (
    'Test set = 189 frames of DriveLM train (EM-VLM4AD 90/5/5 test), not the official val/test server set; '
    'numbers are not comparable to the DriveLM leaderboard.',
    'Question selection = templates present in official val with their val tags; rare templates kept '
    '(priority 22/799, traffic signal 6/799, target action 1/799 frames in val) so their weight is inflated; '
    'the two templates "What are objects to the front right/back right of the ego car?" are excluded so every '
    'frame starts with "What are the important objects..." (as in 797/799 val frames).',
    'Multiple-choice options built with DriveLM convert_data.py rule_based1/2, random seeded (official is unseeded).',
    'Prompt = native InternVL2.5 six-camera template + official question verbatim (MVPruner/Prune2Drive do the '
    'same with DriveMM\'s template); the model was not fine-tuned on multiple-choice prompts.',
    'GPT score uses gpt-3.5-turbo at temperature 0.6 (official): nondeterministic across runs.',
    'gpt_eval.py reads the API key from OPENAI_API_KEY; every other line of evaluation.py/gpt_eval.py is DriveLM\'s.',
)


EXTRACTION_NOTE = ('Multiple-choice answers were reduced to their leading letter before scoring (NOT official: '
                   'the official protocol compares the raw model output with the GT letter). Compare with the '
                   'run on unmodified answers.')


def build_report(results, test_eval, output_rows, id_map):
    from .score import counted_ids
    meta = {m['official_id']: m for m in id_map}
    pred = {r['id']: r for r in output_rows}
    counted = counted_ids(test_eval, output_rows)
    if len(counted[0]) != results['counts']['accuracy'] or len(counted[2]) != results['counts']['language']:
        raise ValueError('Counted ids disagree with the official evaluation run')
    split = {}
    for name, keep in (('multiple_choice', True), ('yes_no_and_other', False)):
        ids = [i for i in counted[0] if meta[i]['mc'] == keep]
        split[name] = dict(count=len(ids), accuracy=(sum(pred[i]['answer'] == meta[i]['answer'] for i in ids) / len(ids)) if ids else None)
    available = Counter(f'{m["category"]}/{",".join(map(str, m["tag"]))}' for m in id_map)
    scored = {tag: dict(Counter(f'{meta[i]["category"]}/{",".join(map(str, meta[i]["tag"]))}' for i in ids))
              for tag, ids in counted.items()}
    extracted = any('raw_answer' in row for row in output_rows)
    return dict(mc_letter_extraction=extracted, official=dict(final_score=results['final_score'], accuracy=results['accuracy'],
                              chatgpt=results['chatgpt'], match=results['match'], language_score=results['language_score'],
                              language=results['language']),
                gpt=results['gpt'], counted=results['counts'], available=dict(available), scored_by_tag=scored,
                accuracy_split=split, deviations=list(DEVIATIONS) + ([EXTRACTION_NOTE] if extracted else []))


def to_markdown(report):
    o = report['official']
    lines = ['# DriveLM official-protocol score (90/5/5 test split)', '',
             f'GPT: `{report["gpt"]}`' + ('  **(stub: NOT an official score)**' if report['gpt'].startswith('stub') else ''), '']
    if report['mc_letter_extraction']:
        lines += ['**NOT official: multiple-choice answers reduced to their leading letter.**', '']
    lines += [
             '| final | accuracy | chatgpt | match | language |', '|---|---|---|---|---|',
             f'| {o["final_score"]:.4f} | {o["accuracy"]:.4f} | {o["chatgpt"]:.2f} | {o["match"]:.2f} | {o["language_score"]:.4f} |', '',
             '| ' + ' | '.join(k.split('/')[-1] for k in o['language']) + ' |', '|' + '---|' * len(o['language']),
             '| ' + ' | '.join(f'{v:.4f}' for v in o['language'].values()) + ' |', '',
             '## Questions scored by the official graph filter', '',
             f'Available (category/tag): {report["available"]}', '',
             f'Scored per tag: {report["scored_by_tag"]}', '',
             f'Accuracy split: {report["accuracy_split"]}', '', '## Known deviations', '']
    lines += [f'- {d}' for d in report['deviations']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    import argparse
    from .build_eval_set import read_eval_set
    parser = argparse.ArgumentParser(description='Write report.json/report.md from score results.')
    parser.add_argument('--results', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--eval-set', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args(argv)
    eval_set = read_eval_set(args.eval_set)
    results = json.loads(Path(args.results).read_text(encoding='utf-8'))
    if results['inputs']['test_eval_json'] != eval_set['manifest']['files']['test_eval.json']:
        raise ValueError('results were not computed on this eval set')
    rep = build_report(results, eval_set['test_eval'], json.loads(Path(args.output_json).read_text(encoding='utf-8')),
                       eval_set['id_map'])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    (out / 'report.md').write_text(to_markdown(rep), encoding='utf-8')
    print(to_markdown(rep))


if __name__ == '__main__':
    main()
