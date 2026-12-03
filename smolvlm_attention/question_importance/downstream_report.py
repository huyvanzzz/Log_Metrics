"""Score saved downstream predictions with the repo's caption metrics."""

import json
from pathlib import Path
from zipfile import ZipFile

from smolvlm_attention.posprune_ablation.report import _csv, _quality


def score_downstream(source, output):
    source, output = Path(source), Path(output)
    names = ('manifest.json', 'results.json', 'summary.json')
    if source.is_dir():
        manifest, results, summary = (json.loads((source / name).read_bytes()) for name in names)
    else:
        with ZipFile(source) as archive:
            manifest, results, summary = (json.loads(archive.read(name)) for name in names)

    def variant_key(row):
        return row['variant'], row['keep']

    ids = [row['eval_id'] for row in manifest['rows']]
    variants = [variant_key(row) for row in summary]
    if (manifest['stage'] != 'downstream' or not ids or ids != [row['eval_id'] for row in results]
            or len(variants) != len(set(variants)) or not variants
            or any(row['questions'] != len(ids) for row in summary)):
        raise ValueError('Supply a complete Notebook 03 output folder or ZIP.')
    paired = []
    for row, result in zip(manifest['rows'], results):
        values = {variant_key(item): item for item in result['variants']}
        if set(values) != set(variants) or len(result['variants']) != len(variants):
            raise ValueError(f"Incomplete variant predictions for question {row['eval_id']}.")
        paired.append(dict(ground_truth=row['answer'], variants=values))

    scores = _quality(paired, variants)
    enriched = [dict(row, **scores[variant_key(row)]) for row in summary]
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / 'summary.csv', enriched)
    (output / 'summary.json').write_text(json.dumps(enriched, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return enriched
