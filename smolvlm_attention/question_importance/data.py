"""Select reproducible cohorts and persist versioned, resumable stage artifacts."""

from collections import defaultdict
from pathlib import Path
import json
import random
from shutil import copyfileobj
from tempfile import mkdtemp
from zipfile import ZipFile

from smolvlm_attention.posprune_ablation.selection import _sample_groups
from smolvlm_inference.cache import record_key, records, digest
from smolvlm_attention.data import _json_write


def load_test(prepared):
    path = Path(prepared) / 'test.jsonl'
    labels_path = Path(__file__).parents[1] / 'posprune_ablation/test_question_types.json'
    labels = json.loads(labels_path.read_text(encoding='utf-8'))
    rows = list(records(path))
    if (digest(path) != labels['prepared_sha256'] or len(rows) != len(labels['labels_by_eval_id'])
            or any(row['eval_id'] != i for i, row in enumerate(rows))):
        raise ValueError('Question importance requires the pinned DriveLM prepared test split.')
    return [dict(row, question_type=labels['question_types'][int(code)])
            for row, code in zip(rows, labels['labels_by_eval_id'])]


def select(rows, size, seed, *, stratified=True, exclude=()):
    excluded_frames = {record_key(row) for row in exclude}
    eligible = [row for row in rows if not excluded_frames or record_key(row) not in excluded_frames]
    if type(size) is not int or not 1 <= size <= len(eligible):
        raise ValueError(f'Sample size must be between 1 and {len(eligible)} eligible questions.')
    if not stratified:
        return [eligible[i] for i in sorted(random.Random(seed).sample(range(len(eligible)), size))]
    groups = defaultdict(list)
    for index, row in enumerate(eligible):
        groups[row['question_type']].append(index)
    chosen, _ = _sample_groups(groups, {name: len(group) for name, group in groups.items()}, size, seed)
    return [eligible[index] for index in sorted(chosen)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _is_artifact(directory, stage):
    manifest = directory / 'manifest.json'
    if not manifest.is_file() or not (directory / 'results.json').is_file():
        return False
    try:
        metadata = read_json(manifest)
    except (OSError, ValueError):
        return False
    return isinstance(metadata, dict) and metadata.get('version') == 1 and metadata.get('stage') == stage


def open_artifact(path, stage, *, work, input_root='/kaggle/input'):
    """Resolve a stage folder or ZIP in a live session or a mounted Kaggle input."""
    work = Path(work)
    if path is None:
        local = work / stage
        if _is_artifact(local, stage):
            return local
        if local.with_suffix('.zip').is_file():
            return open_artifact(local.with_suffix('.zip'), stage, work=work)
        root = Path(input_root)
    else:
        path = Path(path)
        if path.is_file() and path.suffix.lower() == '.zip':
            imports = work / 'imports'
            imports.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(prefix=f'{stage}-', dir=imports))
            with ZipFile(path) as bundle:
                for name in ('manifest.json', 'results.json'):
                    with bundle.open(name) as stream, (folder / name).open('wb') as target:
                        copyfileobj(stream, target)
            if not _is_artifact(folder, stage):
                raise ValueError(f'The ZIP does not contain a {stage} artifact: {path}')
            return folder
        root = path.parent if path.suffix.lower() == '.zip' else path
    if _is_artifact(root, stage):
        return root
    extracted = sorted(manifest.parent for manifest in root.rglob('manifest.json')
                       if _is_artifact(manifest.parent, stage))
    if len(extracted) == 1:
        return extracted[0]
    candidates = extracted or sorted(candidate for candidate in root.rglob(f'{stage}.zip') if candidate.is_file())
    if not candidates:
        raise FileNotFoundError(f'No {stage} artifact found under {root}. Attach the Kaggle input or set '
                                'the path to the folder containing manifest.json and results.json.')
    if len(candidates) > 1:
        choices = '\n'.join(str(candidate) for candidate in candidates)
        raise ValueError(f'Multiple {stage} artifacts found. Set the exact path in the first config cell:\n{choices}')
    return open_artifact(candidates[0], stage, work=work)


class Stage:
    """Resume only when inputs and settings exactly match the recorded manifest."""

    def __init__(self, directory, manifest, rows):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = dict(version=1, **manifest, rows=rows)
        self.parts = self.directory / 'parts'
        self.parts.mkdir(exist_ok=True)
        path = self.directory / 'manifest.json'
        if path.exists():
            if read_json(path) != self.manifest:
                raise ValueError(f'Inputs or settings changed. Choose a new output directory: {self.directory}')
        else:
            _json_write(path, self.manifest)

    def compute(self, evaluate):
        from tqdm.auto import tqdm

        results = []
        for row in tqdm(self.manifest['rows'], desc=self.manifest['stage']):
            path = self.parts / f"{row['eval_id']}.json"
            if not path.exists():
                _json_write(path, dict(eval_id=row['eval_id'], **evaluate(row)))
            result = read_json(path)
            if result['eval_id'] != row['eval_id']:
                raise ValueError(f'Mismatched question ID in {path}')
            results.append(result)
        _json_write(self.directory / 'results.json', results)
        return results


def artifact(directory, expected_stage):
    directory = Path(directory)
    manifest = read_json(directory / 'manifest.json')
    results = read_json(directory / 'results.json')
    if (manifest['version'] != 1 or manifest['stage'] != expected_stage
            or [row['eval_id'] for row in manifest['rows']] != [row['eval_id'] for row in results]):
        raise ValueError(f'Invalid or incomplete {expected_stage} artifact: {directory}')
    return manifest, dict(zip((row['eval_id'] for row in results), results))
