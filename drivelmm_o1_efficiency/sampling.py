"""The measured question set: load, validate, describe and freeze it (2B source: internvl_efficiency/sampling.py).

Default (user decision 2026-12-23): every test question, in file order (4,634). ``--limit N`` takes the first N (smoke
runs) and ``--sample-ids FILE`` an explicit ordered list. The set is copied once, with a representativeness report, into
the output directory as ``efficiency_sample_ids.json``; every configuration then loads that copy and fails if its
checksum differs from the one recorded with its results.
"""
import hashlib
import json
import os
from pathlib import Path

from .config import PROMPT_LEN_TOLERANCE_PCT, SAMPLE_FILE


def sample_checksum(sample_ids):
    """sha256 of the ordered ids (order matters: it is the measurement order)."""
    return hashlib.sha256(json.dumps(list(sample_ids), separators=(',', ':')).encode('utf-8')).hexdigest()


def _validated(ids, valid_ids=None, seed=None):
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
        raise ValueError('sample_ids must be a non-empty list of strings')
    if len(set(ids)) != len(ids):
        raise ValueError('sample_ids contains duplicates')
    if valid_ids is not None:
        unknown = [i for i in ids if i not in valid_ids]
        if unknown:
            raise ValueError(f'{len(unknown)} sample ids are not in the inputs, e.g. {unknown[:3]}')
    return dict(sample_ids=list(ids), sha256=sample_checksum(ids), count=len(ids), seed=seed)


def load_sample(path, *, valid_ids=None):
    """Read and validate a sample file. A bare JSON list of ids is accepted."""
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(value, list):
        value = dict(sample_ids=value)
    if not isinstance(value, dict) or 'sample_ids' not in value:
        raise ValueError(f'{path}: expected a list of ids or an object with "sample_ids"')
    sample = _validated(value['sample_ids'], valid_ids, value.get('seed'))
    if 'count' in value and value['count'] != sample['count']:
        raise ValueError(f'Recorded count {value["count"]} differs from {sample["count"]} ids')
    if 'sha256' in value and value['sha256'] != sample['sha256']:
        raise ValueError('Sample checksum differs from the recorded sha256: the ids changed')
    return sample


def select_rows(sample_ids, rows):
    """Rows in sample order."""
    by_id = {r['sample_id']: r for r in rows}
    missing = [i for i in sample_ids if i not in by_id]
    if missing:
        raise ValueError(f'{len(missing)} sample ids are missing from the inputs, e.g. {missing[:3]}')
    return [by_id[i] for i in sample_ids]


def verify_subset_representativeness(sample_ids, full_rows):
    """Compare the measured set with all questions: frames covered, mean prompt length (|delta| < 1 %), question types."""
    chosen = set(sample_ids)
    subset = [r for r in full_rows if r['sample_id'] in chosen]
    if len(subset) != len(chosen):
        raise ValueError('Some sample ids are not in the full rows')
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    frames_all, frames_sub = {r['frame'] for r in full_rows}, {r['frame'] for r in subset}
    full_len, sub_len = mean([len(r['input_ids']) for r in full_rows]), mean([len(r['input_ids']) for r in subset])
    prompt_diff = 100 * abs(sub_len - full_len) / full_len
    types = sorted({str(r['qtype']) for r in full_rows})
    report = dict(count=len(subset), full_count=len(full_rows), frame_coverage=dict(covered=len(frames_sub), total=len(frames_all)),
                  mean_prompt_len_subset=sub_len, mean_prompt_len_full=full_len, prompt_len_rel_diff_pct=prompt_diff,
                  qtype_proportions={t: dict(subset=sum(str(r['qtype']) == t for r in subset) / len(subset),
                                             full=sum(str(r['qtype']) == t for r in full_rows) / len(full_rows)) for t in types})
    report['checks'] = dict(all_frames_covered=frames_sub == frames_all, prompt_len_within_1pct=prompt_diff < PROMPT_LEN_TOLERANCE_PCT)
    return report


def prepare_sample_file(output_dir, full_rows, *, source=None, limit=None):
    """The frozen sample of ``<output_dir>/efficiency_sample_ids.json``.

    Written once from ``source`` (a sample file), ``limit`` (first N rows) or, by default, every row in order, and never
    replaced: a later request for different ids is an error."""
    if source is not None and limit is not None:
        raise ValueError('give either a sample file or a limit, not both')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be a positive integer')
    output_dir = Path(output_dir)
    saved = output_dir / SAMPLE_FILE
    valid = {r['sample_id'] for r in full_rows}
    if source is not None:
        requested = load_sample(source, valid_ids=valid)
    elif limit is not None:
        requested = _validated([r['sample_id'] for r in full_rows[:limit]], valid)
    else:
        requested = None
    if saved.exists():
        sample = load_sample(saved, valid_ids=valid)
        if requested is not None and requested['sha256'] != sample['sha256']:
            raise ValueError(f'{saved} already holds a different sample; it is immutable. Use a new output directory.')
        return sample
    sample = requested or _validated([r['sample_id'] for r in full_rows], valid)
    report = verify_subset_representativeness(sample['sample_ids'], full_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    body = dict(seed=sample['seed'], count=sample['count'], sample_ids=sample['sample_ids'], sha256=sample['sha256'], representativeness=report)
    temporary = saved.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(body, indent=1), encoding='utf-8')
    os.replace(temporary, saved)
    return sample
