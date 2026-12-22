"""The shared 2,000-question subset: load, validate and describe it. Drawing the sample is done outside this package.

The sample is a JSON file with the ordered ``sample_ids`` (optionally ``seed``, ``count``, ``sha256``). It is copied once,
with a representativeness report, into the output directory as ``efficiency_sample_ids.json``; every configuration
then loads that copy and fails if its checksum differs from the one recorded with its results.
"""
import hashlib
import json
import os
from pathlib import Path

from .config import (GEN_LEN_TOLERANCE_PCT, MEAN_K_TOLERANCE, PROMPT_LEN_TOLERANCE_PCT, SAMPLE_FILE)


def sample_checksum(sample_ids):
    """sha256 of the ordered ids (order matters: it is the measurement order)."""
    return hashlib.sha256(json.dumps(list(sample_ids), separators=(',', ':')).encode('utf-8')).hexdigest()


def load_sample(path, *, valid_ids=None):
    """Read and validate a sample file. A bare JSON list of ids is accepted."""
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(value, list):
        value = dict(sample_ids=value)
    if not isinstance(value, dict) or 'sample_ids' not in value:
        raise ValueError(f'{path}: expected a list of ids or an object with "sample_ids"')
    ids = value['sample_ids']
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
        raise ValueError('sample_ids must be a non-empty list of strings')
    if len(set(ids)) != len(ids):
        raise ValueError('sample_ids contains duplicates')
    if 'count' in value and value['count'] != len(ids):
        raise ValueError(f'Recorded count {value["count"]} differs from {len(ids)} ids')
    digest = sample_checksum(ids)
    if 'sha256' in value and value['sha256'] != digest:
        raise ValueError('Sample checksum differs from the recorded sha256: the ids changed')
    if valid_ids is not None:
        unknown = [i for i in ids if i not in valid_ids]
        if unknown:
            raise ValueError(f'{len(unknown)} sample ids are not in the inputs, e.g. {unknown[:3]}')
    return dict(sample_ids=list(ids), sha256=digest, count=len(ids), seed=value.get('seed'))


def select_rows(sample_ids, rows):
    """Rows in sample order."""
    by_id = {r['sample_id']: r for r in rows}
    missing = [i for i in sample_ids if i not in by_id]
    if missing:
        raise ValueError(f'{len(missing)} sample ids are missing from the inputs, e.g. {missing[:3]}')
    return [by_id[i] for i in sample_ids]


def _prompt_length(row):
    return len(row['input_ids']) if 'input_ids' in row else row['prompt_length']


def verify_subset_representativeness(sample_ids, full_rows, router_k_by_id=None, *, acc_type_by_id=None):
    """Compare the subset with the full question set. ``checks`` holds the pass/fail of each criterion:
    every frame covered, |delta mean prompt length| < 1 %, and, when the data is given,
    |delta mean K| < 0.5 (``router_k_by_id``) and |delta mean generated length| < 2 % (``generated_length`` in rows)."""
    chosen = set(sample_ids)
    subset = [r for r in full_rows if r['sample_id'] in chosen]
    if len(subset) != len(chosen):
        raise ValueError('Some sample ids are not in the full rows')
    mean = lambda values: sum(values) / len(values)
    frames_all = {r['feature_index'] for r in full_rows}
    frames_sub = {r['feature_index'] for r in subset}
    full_len, sub_len = mean([_prompt_length(r) for r in full_rows]), mean([_prompt_length(r) for r in subset])
    prompt_diff = 100 * abs(sub_len - full_len) / full_len
    report = dict(
        count=len(subset), full_count=len(full_rows),
        frame_coverage=dict(covered=len(frames_sub), total=len(frames_all)),
        mean_prompt_len_subset=sub_len, mean_prompt_len_full=full_len, prompt_len_rel_diff_pct=prompt_diff)
    checks = dict(all_frames_covered=frames_sub == frames_all,
                  prompt_len_within_1pct=prompt_diff < PROMPT_LEN_TOLERANCE_PCT)
    if acc_type_by_id is not None:
        label = lambda r: acc_type_by_id.get(r['sample_id']) or 'open_ended'
        types = sorted({label(r) for r in full_rows})
        report['acc_type_proportions'] = {
            t: dict(subset=sum(label(r) == t for r in subset) / len(subset),
                    full=sum(label(r) == t for r in full_rows) / len(full_rows)) for t in types}
    if router_k_by_id is not None:
        k_sub, k_full = mean([router_k_by_id[r['sample_id']] for r in subset]), mean(
            [router_k_by_id[r['sample_id']] for r in full_rows])
        report.update(mean_k_subset=k_sub, mean_k_full=k_full, mean_k_abs_diff=abs(k_sub - k_full))
        checks['mean_k_within_0_5'] = abs(k_sub - k_full) < MEAN_K_TOLERANCE
    if all('generated_length' in r for r in full_rows):
        g_sub, g_full = mean([r['generated_length'] for r in subset]), mean([r['generated_length'] for r in full_rows])
        report.update(mean_gen_len_subset=g_sub, mean_gen_len_full=g_full,
                      gen_len_rel_diff_pct=100 * abs(g_sub - g_full) / g_full)
        checks['gen_len_within_2pct'] = report['gen_len_rel_diff_pct'] < GEN_LEN_TOLERANCE_PCT
    report['checks'] = checks
    return report


def prepare_sample_file(output_dir, full_rows, *, source=None, acc_type_by_id=None, router_k_by_id=None):
    """Return the validated sample stored in ``<output_dir>/efficiency_sample_ids.json``.

    The file is written once, from ``source``, together with the representativeness report, and never replaced:
    a later ``source`` with different ids is an error. Without ``source`` the stored file is used."""
    output_dir = Path(output_dir)
    saved = output_dir / SAMPLE_FILE
    valid = {r['sample_id'] for r in full_rows}
    if saved.exists():
        sample = load_sample(saved, valid_ids=valid)
        if source is not None and load_sample(source, valid_ids=valid)['sha256'] != sample['sha256']:
            raise ValueError(f'{saved} already holds a different sample; it is immutable. Use a new output directory.')
        return sample
    if source is None:
        raise ValueError(f'No {SAMPLE_FILE} in {output_dir}; pass the sample file with --sample-ids')
    sample = load_sample(source, valid_ids=valid)
    report = verify_subset_representativeness(sample['sample_ids'], full_rows, router_k_by_id,
                                              acc_type_by_id=acc_type_by_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    body = dict(seed=sample['seed'], count=sample['count'], sample_ids=sample['sample_ids'], sha256=sample['sha256'],
                representativeness=report)
    temporary = saved.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(body, indent=1), encoding='utf-8')
    os.replace(temporary, saved)
    return sample
