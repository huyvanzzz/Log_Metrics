"""Generation, cache and attention plumbing for the val+test eval set (399 frames, 10,531 questions).

Everything here only composes existing, unmodified modules:
  rows file            internvl_drivelm_official_eval.build_rows_file (val_test.jsonl)
  prompt + tokenising  internvl_drivelm_val.data.tokenize_val_rows
  visual cache         internvl_drivelm_val.cache.build_or_load_val_cache (frames missing from the source cache)
  24-layer attention   internvl_drivelm_val.attention.build_or_load_val_attention (P_last + prior_q)
  generation           internvl_drivelm_val.runtime.run_val_benchmark (Full_1536, natural EOS, greedy, 2 GPUs)

Test-split plain questions may reuse an existing predictions file; every val question and every multiple-choice
question is generated. A seeded sample of the reused rows is regenerated so the reused file can be compared.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

from internvl_benchmark.cache import CAMERAS, _paths, frame_key
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl

from .build_merged_eval_set import EXPECTED_FRAMES, EXPECTED_MC, EXPECTED_TOTAL
from .build_rows_file import read_rows
from .config import PREPARED_ID
from .predictions import extract_letter

CONFIG = 'Full_1536'
FRAME_SHAPE = (6, 256, 2048)
LETTERS = ('A', 'B', 'C', 'D')
ROWS_FILE_NAME = 'val_test.jsonl'
CHECK_COUNT = 200


# ---------------------------------------------------------------- rows / frames / split

def load_rows(path, *, expect_full=True):
    rows = read_rows(path)
    if expect_full:
        frames = len(unique_frames(rows))
        mc = sum(bool(r['mc']) for r in rows)
        if (len(rows), frames, mc) != (EXPECTED_TOTAL, EXPECTED_FRAMES, EXPECTED_MC):
            raise ValueError(f'{path}: expected {EXPECTED_TOTAL} rows / {EXPECTED_FRAMES} frames / {EXPECTED_MC} MC, '
                             f'got {len(rows)} / {frames} / {mc}')
    return rows


def fetch_rows_from_hub(revision='main'):
    """Download val_test.jsonl from the prepared-data dataset; returns (local path, resolved commit)."""
    from huggingface_hub import HfApi, hf_hub_download
    commit = HfApi().dataset_info(PREPARED_ID, revision=revision).sha
    if not isinstance(commit, str) or len(commit) != 40:
        raise ValueError('Rows revision did not resolve to a commit')
    return hf_hub_download(PREPARED_ID, ROWS_FILE_NAME, repo_type='dataset', revision=commit), commit


def unique_frames(rows):
    """Frames in first-appearance order: dict(key, paths (CAMERAS order), split)."""
    seen, frames = set(), []
    for r in rows:
        key = frame_key(r['camera_paths'])
        if key not in seen:
            seen.add(key)
            frames.append(dict(key=key, paths=_paths(r['camera_paths']), split=r['split']))
    return frames


def select_smoke_frames(rows, count):
    """Rows of `count` frames, half from each split (first appearance), for a pipeline smoke test."""
    if count < 2:
        raise ValueError('A smoke run needs at least 2 frames (one per split)')
    take = {'test': count // 2, 'val': count - count // 2}
    chosen = set()
    for frame in unique_frames(rows):
        if take.get(frame['split'], 0) > 0:
            take[frame['split']] -= 1
            chosen.add(frame['key'])
    if take['test'] or take['val']:
        raise ValueError('Not enough frames in one split for the requested smoke size')
    return [r for r in rows if frame_key(r['camera_paths']) in chosen]


def split_rows(rows, check_count=CHECK_COUNT, *, seed=0, reuse_test_plain=True):
    """generate: val rows + every multiple-choice row (+ check rows); reuse: test plain rows; check: seeded sample of reuse.

    reuse_test_plain=False: every row is generated, nothing is reused and there is no check sample.
    """
    if not reuse_test_plain:
        return dict(generate=list(rows), reuse=[], check=[])
    reuse = [r for r in rows if r['split'] == 'test' and not r['mc']]
    take = min(int(check_count), len(reuse))
    chosen = set()
    if take:
        rng = np.random.Generator(np.random.PCG64(seed))
        chosen = {reuse[int(i)]['official_id'] for i in rng.choice(len(reuse), size=take, replace=False)}
    generate = [r for r in rows if r['split'] != 'test' or r['mc'] or r['official_id'] in chosen]
    return dict(generate=generate, reuse=reuse, check=[r for r in reuse if r['official_id'] in chosen])


# ---------------------------------------------------------------- visual cache

def find_source_cache(model_identity, cache_input=''):
    """(projected array, frame_key -> index) of an existing validated cache, or None when none exists on this machine."""
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    try:
        directory = find_cache(cache_input)
    except ValueError as exc:
        if not cache_input and str(exc).startswith('Found 0 '):
            return None
        raise
    receipt = validate_analysis_cache(directory, model_identity=model_identity)
    projected = np.load(Path(receipt['path']) / 'projected.npy', mmap_mode='r')
    if projected.shape[0] != len(receipt['index']):
        raise ValueError('Projected cache size does not match its index')
    return projected, receipt['index']


def default_resolve_images(image_input='', destination='/kaggle/working/requested_images', download_workers=8):
    """Callable mapping frame path lists to absolute local paths; downloads missing images from the pinned image dataset."""
    from internvl_benchmark.cache import _resolve_images

    def resolve(paths_list):
        found = _resolve_images(paths_list, image_input, destination, download_workers=download_workers)
        return [[str(found[p]) for p in paths] for paths in paths_list]
    return resolve


def _cache_complete(out_dir, frames):
    meta_path = Path(out_dir) / 'cache_meta.json'
    if not meta_path.is_file():
        return False
    meta = read_json(meta_path)
    if not meta.get('complete') or meta.get('frame_keys') != [f['key'] for f in frames]:
        return False
    arr = np.load(str(Path(out_dir) / 'projected.npy'), mmap_mode='r')
    return tuple(arr.shape) == (len(frames), *FRAME_SHAPE) and arr.dtype == np.float16


def assemble_eval_cache(frames, out_dir, *, source, resolve_images, model_dir, extractor_fn=None):
    """One projected.npy [len(frames),6,256,2048] fp16 for exactly these frames, in this order.

    Frames found in `source` ((array, frame_key -> index) or None) are copied; the rest are extracted
    (resumable, via build_or_load_val_cache). The extracted part has only shape/dtype/finite checks.
    """
    from internvl_drivelm_val.cache import build_or_load_val_cache

    out_dir = Path(out_dir)
    if _cache_complete(out_dir, frames):
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    array, index = source if source is not None else (None, {})
    if array is not None and tuple(array.shape[1:]) != FRAME_SHAPE:
        raise ValueError(f'Source cache shape {tuple(array.shape)} does not end with {FRAME_SHAPE}')
    missing = [f for f in frames if f['key'] not in index]
    new_dir = out_dir / 'new_frames'
    new_index = {}
    if missing:
        absolute = resolve_images([f['paths'] for f in missing])
        build_or_load_val_cache(new_dir, absolute, str(model_dir), extractor_fn=extractor_fn)
        new_index = {f['key']: i for i, f in enumerate(missing)}
    new_array = np.load(str(new_dir / 'projected.npy'), mmap_mode='r') if missing else None
    target = np.lib.format.open_memmap(str(out_dir / 'projected.npy'), mode='w+', dtype=np.float16, shape=(len(frames), *FRAME_SHAPE))
    try:
        for i, f in enumerate(frames):
            target[i] = array[index[f['key']]] if f['key'] in index else new_array[new_index[f['key']]]
        target.flush()
    finally:
        del target, new_array
    atomic_json(out_dir / 'index.json', {f['key']: i for i, f in enumerate(frames)})
    atomic_json(out_dir / 'cache_meta.json', dict(
        complete=True, num_frames=len(frames), shape=[len(frames), *FRAME_SHAPE], dtype='float16',
        camera_order=list(CAMERAS), frame_names=[[Path(p).name for p in f['paths']] for f in frames],
        frame_keys=[f['key'] for f in frames], from_source=len(frames) - len(missing), newly_extracted=len(missing)))
    shutil.rmtree(new_dir, ignore_errors=True)
    return out_dir


# ---------------------------------------------------------------- tokenised rows / run directory

def make_run_rows(rows, cache_index, model_dir, *, tokenizer=None, conv_factory=None):
    """Rows in the shape the existing val worker/attention code expects (id = official DriveLM id)."""
    from internvl_drivelm_val.data import tokenize_val_rows
    raw = []
    for r in rows:
        key = frame_key(r['camera_paths'])
        if key not in cache_index:
            raise ValueError(f'{r["official_id"]}: frame missing from the cache')
        raw.append(dict(id=r['official_id'], official_id=r['official_id'], eval_id=int(r['eval_id']), sample_id=r['sample_id'],
                        split=r['split'], category=r['category'], tag=r['tag'], mc=bool(r['mc']),
                        question=r['question'], raw_question=r['question'], feature_index=int(cache_index[key])))
    return tokenize_val_rows(raw, str(model_dir), tokenizer=tokenizer, conv_factory=conv_factory)


def write_run_dir(root, generate_rows, *, model_dir, cache_dir, num_frames, batch_size_full=4, num_gpus=2):
    """Directory consumed by internvl_drivelm_val.runtime.run_val_benchmark(root, configs_to_run=['Full_1536'])."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir)
    atomic_jsonl(root / 'inputs.jsonl', list(generate_rows))
    atomic_json(root / 'execution.json', dict(model_dir=str(model_dir), cache_dir=str(cache_dir),
                                              projected_path=str(cache_dir / 'projected.npy')))
    atomic_json(root / 'run.json', dict(
        schema='internvl-drivelm-val-v1', configs=[CONFIG], k=64,  # k is read by the worker but unused for Full_1536
        batch_size_full=int(batch_size_full), batch_size_topk=int(batch_size_full),
        config_batch_sizes={CONFIG: int(batch_size_full)}, count=len(generate_rows), num_frames=int(num_frames),
        num_gpus=int(num_gpus)))
    return root


def collect_generated(root):
    """official id -> dict(answer, stop_reason, generated_length, eval_id) from the worker batch files."""
    out = {}
    for path in sorted((Path(root) / 'configs' / CONFIG / 'batches').glob('batch_*.jsonl')):
        for rec in read_jsonl(path):
            if rec['id'] in out:
                raise ValueError(f'Duplicate generated id {rec["id"]}')
            out[rec['id']] = dict(answer=str(rec['answer']), stop_reason=rec.get('stop_reason', ''),
                                  generated_length=int(rec.get('generated_length', 0)), eval_id=int(rec['eval_id']))
    return out


# ---------------------------------------------------------------- merge / reports

def index_reused_predictions(predictions):
    """sample_id -> prediction row. Rows carrying a reference-length quota are refused (they used GT information)."""
    out = {}
    for p in predictions:
        if 'quota' in p:
            raise ValueError('Reused predictions carry a "quota" field (cut at the reference length); ask before scoring them')
        if p['sample_id'] in out:
            raise ValueError(f'Duplicate reused prediction {p["sample_id"]}')
        out[p['sample_id']] = p
    return out


def merge_predictions(rows, reused, generated):
    """reused=None: every answer comes from `generated`."""
    output = []
    for r in rows:
        if reused is not None and r['split'] == 'test' and not r['mc']:
            pred = reused.get(r['sample_id'])
            if pred is None:
                raise ValueError(f'{r["sample_id"]}: no reused prediction')
            if pred['question'] != r['question']:
                raise ValueError(f'{r["sample_id"]}: reused question differs from the eval row')
            if 'reference' in pred and pred['reference'] != r['answer']:
                raise ValueError(f'{r["sample_id"]}: reused reference differs from the eval row answer')
            answer = str(pred['prediction'])
        else:
            record = generated.get(r['official_id'])
            if record is None:
                raise ValueError(f'{r["official_id"]}: no generated answer')
            answer = str(record['answer'])
        output.append(dict(id=r['official_id'], question=r['question'], gt_answer=r['answer'], answer=answer))
    return output


def compare_check(check_rows, reused, generated, *, limit=10):
    """How often regenerating a reused test row (adapter main, Full_1536) gives the reused answer."""
    identical, differences = 0, []
    for r in check_rows:
        old, new = str(reused[r['sample_id']]['prediction']), generated[r['official_id']]['answer']
        if old == new:
            identical += 1
        elif len(differences) < limit:
            differences.append(dict(official_id=r['official_id'], sample_id=r['sample_id'], question=r['question'],
                                    reused=old, generated=new))
    count = len(check_rows)
    return dict(count=count, identical=identical, identical_rate=identical / count if count else None, differences=differences)


def _mc_kind(row):
    return 'behavior' if row['category'] == 'behavior' else 'moving_status'


def mc_stats(rows, generated):
    """Exact-letter and exact-match counts for the multiple-choice answers (verbatim; no normalisation)."""
    def empty():
        return dict(count=0, exact_letter=0, correct=0, leading_letter=0)
    total, by_kind = empty(), {}
    for r in rows:
        if not r['mc']:
            continue
        answer = generated[r['official_id']]['answer']
        for bucket in (total, by_kind.setdefault(_mc_kind(r), empty())):
            bucket['count'] += 1
            bucket['exact_letter'] += int(answer in LETTERS)
            bucket['correct'] += int(answer == r['answer'])
            bucket['leading_letter'] += int(extract_letter(answer) is not None)
    return dict(total, by_kind=by_kind)


def generation_report(rows, parts, generated, *, adapter, rows_source, reused_file, check):
    ids = {r['official_id'] for r in parts['generate']}
    return dict(
        rows=len(rows), generated=len(parts['generate']), reused=len(parts['reuse']),
        stop_length=sum(v['stop_reason'] == 'length' for k, v in generated.items() if k in ids),
        adapter=adapter, rows_source=rows_source, reused_file=None if reused_file is None else str(reused_file), check=check,
        mc=mc_stats(rows, generated),
        generation='Full_1536, natural EOS, greedy, max_new_tokens=512 (internvl_topk_benchmark.config.GENERATION)',
        note=('Every answer was generated with the adapter above (no reused predictions). `leading_letter` counts are a non-official diagnostic.'
              if reused_file is None else
              'Test plain answers come from reused_file; its adapter commit and pruning config are NOT recorded in the file '
              'and are not verified by code. `check` compares a seeded sample regenerated with the adapter above. '
              '`leading_letter` counts are a non-official diagnostic.'))


def write_outputs(out_dir, output_rows, report):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'output.json').write_text(json.dumps(output_rows, indent=4, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'generation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return out_dir / 'output.json', out_dir / 'generation_report.json'


def read_predictions(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
