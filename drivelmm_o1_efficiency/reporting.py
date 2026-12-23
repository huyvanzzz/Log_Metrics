"""Summary tables: summary.json, summary.csv, summary.md (Prune2Drive Table 4 columns + Sel.) and environment.json.

2B source: internvl_efficiency/reporting.py (32 layers here)."""
import csv
import json
from pathlib import Path

from .config import CONFIGS, LAYERS
from .metrics import speedup

COLUMNS = ['Config', '#Tokens', 'Prefill (ms)', 'Speedup (Pre.)', 'Sel. (ms)', 'Decode (ms/tok)', 'Speedup (Dec.)', 'FLOPs (%)', 'KV Cache (MB)']

NOTES = [
    f'#Tokens: visual tokens per layer, averaged over the {LAYERS} layers and the samples (from the real layer counts).',
    'Prefill (ms): LLM only on cached Part A visual features (ViT and MLP excluded), batch size 1, BF16; Sel. (ms) is part of it.',
    'Decode (ms/tok): mean over fixed decode steps per sample (EOS ignored, unified across datasets).',
    f'FLOPs (%): LLM layers only ({LAYERS} layers + last-token lm_head), selection overhead excluded, relative to base.',
    'KV Cache (MB): K+V after prefill, batch size 1 (checked against the real tensors on the first sample of every config).',
    "Prefill of the pruned methods includes the host synchronisations inside the engine's token selection.",
]


def build_summary(results):
    """One table row per configuration, in canonical order; ratios are relative to ``base`` when it is present."""
    base = results.get('base')
    rows = []
    for name in [c for c in CONFIGS if c in results] + [c for c in results if c not in CONFIGS]:
        r = results[name]
        rows.append({
            'Config': name,
            '#Tokens': r['tokens'],
            'Prefill (ms)': r['prefill_ms'],
            'Speedup (Pre.)': speedup(base['prefill_ms'], r['prefill_ms']) if base else None,
            'Sel. (ms)': r['selection_ms'],
            'Decode (ms/tok)': r['decode_ms_per_token'],
            'Speedup (Dec.)': speedup(base['decode_ms_per_token'], r['decode_ms_per_token']) if base else None,
            'FLOPs (%)': (100.0 * r['prefill_flops'] / base['prefill_flops']) if base else None,
            'KV Cache (MB)': r['kv_cache_mb'],
        })
    return rows


def _cell(value, digits=2):
    return 'n/a' if value is None else f'{value:.{digits}f}'


def _markdown(table, sample):
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    for row in table:
        cells = [row['Config'], _cell(row['#Tokens']), _cell(row['Prefill (ms)']), _cell(row['Speedup (Pre.)']), _cell(row['Sel. (ms)']),
                 _cell(row['Decode (ms/tok)']), _cell(row['Speedup (Dec.)']), _cell(row['FLOPs (%)'], 1), _cell(row['KV Cache (MB)'], 1)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    head = f'DriveLMM-o1 8B, {sample["count"]} questions, sha256 `{sample["sha256"]}`.'
    return '\n'.join(['# Efficiency summary', '', head, '', *lines, '', *[f'- {note}' for note in NOTES], ''])


def write_reports(output_dir, results, *, environment, sample):
    """Write the four report files and return their paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = build_summary(results)
    paths = [out / 'summary.json', out / 'summary.csv', out / 'summary.md', out / 'environment.json']
    paths[0].write_text(json.dumps(dict(sample=sample, table=table, configs=results, notes=NOTES), indent=1), encoding='utf-8')
    with open(paths[1], 'w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for row in table:
            writer.writerow(['' if row[c] is None else row[c] for c in COLUMNS])
    paths[2].write_text(_markdown(table, sample), encoding='utf-8')
    paths[3].write_text(json.dumps(environment, indent=1), encoding='utf-8')
    return paths
