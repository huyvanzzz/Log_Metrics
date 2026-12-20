"""Questions, tokenized prompts, the downloaded feature cache and the batch plan."""
import json
from pathlib import Path

from .files import read_json as _read, write_json as _json
from drivemm_cache.cache import CacheReader, fingerprint
from . import prompt
from .sources import (MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, OFFICIAL_TRAIN_SHA256, PREPARED_ID, PREPARED_REVISION,
                      PREPARED_SHA256, SCHEMA, TEST_QUESTIONS, sha256)

CACHE_FILES = ('index.json', 'manifest.json', 'README.md', 'features.npy')
# A Dataset made from a zip of the cache folder keeps the files in this subfolder.
CACHE_SUBDIR = 'drivemm_test_cache'


def read_rows(prepared_file, expected=TEST_QUESTIONS):
    """The test questions in file order; eval_id must be 0..n-1 and sample_id unique."""
    rows = []
    with Path(prepared_file).open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get('split', 'test') != 'test':
                raise ValueError('Expected only test rows')
            rows.append(dict(eval_id=int(item['eval_id']), sample_id=item['sample_id'], question=item['question'],
                             answer=item['answer'], camera_paths=item['camera_paths']))
    if len(rows) != expected or [r['eval_id'] for r in rows] != list(range(expected)):
        raise ValueError(f'Expected {expected} test rows with eval_id 0..{expected - 1}, found {len(rows)}')
    if len({r['sample_id'] for r in rows}) != expected:
        raise ValueError('Duplicate sample_id')
    return rows


def download_cache(handle, directory, downloader=None):
    """Download the cache files of a pinned Kaggle Dataset version (`owner/dataset/versions/N`) to local disk."""
    import re
    import shutil
    if not re.fullmatch(r'[\w-]+/[\w-]+/versions/[1-9][0-9]*', handle or ''):
        raise ValueError('Set CACHE_DATASET to the pinned handle owner/dataset/versions/N')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    origin = directory / '.kaggle-source.json'
    if origin.exists() and _read(origin)['handle'] != handle:
        raise ValueError('This folder holds another dataset version; choose a new folder')
    if downloader is None:
        import kagglehub
        downloader = kagglehub.dataset_download
    from tqdm.auto import tqdm
    for name in tqdm(CACHE_FILES, desc='Kaggle cache files', unit='file'):
        target = directory / name
        if target.is_file():
            continue
        error = None
        for remote in (name, f'{CACHE_SUBDIR}/{name}'):
            try:
                found = Path(downloader(handle, path=remote, output_dir=str(directory)))
            except Exception as exc:  # kagglehub raises different types for a missing file
                error = exc
                continue
            for candidate in (found / name if found.is_dir() else found, directory / remote):
                if candidate.is_file():
                    if candidate.resolve() != target.resolve():
                        shutil.move(str(candidate), str(target))
                    break
            if target.is_file():
                break
        if not target.is_file():
            raise FileNotFoundError(f'{name} is not in {handle} (tried the root and {CACHE_SUBDIR}/): {error}')
    _json(origin, dict(handle=handle))
    return directory


def tokenize_prompts(rows, model_dir, output, tokenizer=None, *, attention=False):
    """Token ids of every prompt; reused from `output` when the identity (questions, tokenizer, code) is unchanged."""
    model_dir = Path(model_dir)
    identity = fingerprint(dict(questions=[r['question'] for r in rows], multi_prompt=prompt.MULTI_PROMPT,
                                tokenizer_sha256=sha256(model_dir / 'tokenizer.json'),
                                tokenizer_config_sha256=sha256(model_dir / 'tokenizer_config.json'),
                                train_py_sha256=OFFICIAL_TRAIN_SHA256))
    if attention:
        identity = fingerprint(dict(inputs=identity, spans='mvpruner-v1'))
    output = Path(output)
    if output.exists():
        stored = _read(output)
        if stored['identity'] == identity:
            return {int(k): v for k, v in stored['input_ids'].items()}, identity
    tokenizer = tokenizer or prompt.prepare_tokenizer(model_dir)
    preprocess = prompt.load_preprocess_llama3()
    from tqdm.auto import tqdm
    ids, extra = {}, {}
    for r in tqdm(rows, desc='Tokenize prompts', unit='question'):
        e = r['eval_id']
        if attention:
            ids[e], span = prompt.build_input_ids(r['question'], tokenizer, preprocess, with_span=True)
            extra.setdefault('question_spans', {})[str(e)] = span
        else:
            ids[e] = prompt.build_input_ids(r['question'], tokenizer, preprocess)
    _json(output, dict(identity=identity, input_ids={str(k): v for k, v in ids.items()}, **extra))
    return ids, identity


def run_identity(rows, cache_manifest, inputs_identity, generation):
    return dict(schema=SCHEMA, model=dict(id=MODEL_ID, revision=MODEL_REVISION, dtype='float16', attention='sdpa'),
                official_code=dict(commit=OFFICIAL_COMMIT, train_py_sha256=OFFICIAL_TRAIN_SHA256),
                test=dict(id=PREPARED_ID, revision=PREPARED_REVISION, sha256=PREPARED_SHA256, count=len(rows)),
                cache=dict(fingerprint=cache_manifest['fingerprint'], features_sha256=cache_manifest['features_sha256']),
                inputs_identity=inputs_identity, generation=generation)


def frame_rows(rows, reader):
    """eval_id -> row of the cache holding that question's six camera feature maps."""
    return {r['eval_id']: reader.row(r['camera_paths']) for r in rows}


def plan_batches(pending, frame_of, lengths, size):
    """Batches of at most `size` questions sharing one frame (so the six images are the same), shortest prompts together."""
    by_frame = {}
    for eval_id in pending:
        by_frame.setdefault(frame_of[eval_id], []).append(eval_id)
    batches = []
    for frame in sorted(by_frame):
        ordered = sorted(by_frame[frame], key=lambda e: (lengths[e], e))
        for start in range(0, len(ordered), size):
            batches.append((frame, ordered[start:start + size]))
    return batches


def load_cache(directory):
    return CacheReader(directory)
