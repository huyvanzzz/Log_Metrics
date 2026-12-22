"""Relative-path, checksummed per-config batch transactions (no quota field anywhere)."""
from pathlib import Path
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl, digest, identity
from .config import SCHEMA, VISUAL, method_config

EOS = 92542
MAX_NEW_TOKENS = 512
PREDICTION_FIELDS = ('sample_id', 'eval_id', 'question', 'reference', 'prediction',
                     'generated_ids', 'generated_length', 'stop_reason')


def safe_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Unsafe output path')
    return path


def read_run(root):
    root = Path(root)
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA or identity(run['experiment']) != run['fingerprint']:
        raise ValueError('Run identity mismatch')
    if digest(root / 'inputs.jsonl') != run['inputs_sha256']:
        raise ValueError('Input mapping checksum mismatch')
    rows = read_jsonl(root / 'inputs.jsonl')
    if 'mapping' in run['experiment'] and identity(rows) != run['experiment']['mapping']:
        raise ValueError('Input mapping differs from experiment')
    if 'count' in run['experiment'] and len(rows) != run['experiment']['count']:
        raise ValueError('Input count differs from experiment')
    return run


def initialize(root, experiment, rows, mode):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if 'count' in experiment and len(rows) != experiment['count']:
        raise ValueError('Input count differs from experiment')
    with FileLock(str(root / 'prepare.lock')):
        if (root / 'run.json').exists():
            run = read_run(root)
            if mode == 'measure':
                raise FileExistsError('Run exists; use auto/resume or a new output root')
            if run['experiment'] != experiment or read_jsonl(root / 'inputs.jsonl') != rows:
                raise ValueError('Resume identity mismatch; choose a new output root')
        else:
            if mode == 'resume':
                raise FileNotFoundError('No run to resume')
            if (root / 'inputs.jsonl').exists() and read_jsonl(root / 'inputs.jsonl') != rows:
                raise ValueError('Orphan inputs differ')
            atomic_jsonl(root / 'inputs.jsonl', rows)
            run = dict(schema=SCHEMA, experiment=experiment, fingerprint=identity(experiment),
                       inputs_sha256=digest(root / 'inputs.jsonl'))
            atomic_json(root / 'run.json', run)
    return run


def _project(row):
    return {name: row[name] for name in PREDICTION_FIELDS}


class BatchStore:
    def __init__(self, root, run, method):
        spec = method_config(method)
        self.root = Path(root)
        self.run = run
        self.method = spec['name']
        self.spec = spec
        self.folder = self.root / 'configs' / spec['name']
        self.inputs = read_jsonl(self.root / 'inputs.jsonl')
        self.batch = run['experiment']['batch_size']
        self.count = len(self.inputs)
        self.fingerprint = identity(dict(experiment=run['fingerprint'], method=self.method, spec=spec))

    def expected(self, start):
        if type(start) is not int or start < 0 or start >= self.count or start % self.batch:
            raise ValueError('Invalid batch offset')
        return self.inputs[start:start + self.batch]

    def load(self, start):
        path = self.folder / 'batches' / f'{start:06d}.json'
        if not path.exists():
            return None
        try:
            value = read_json(path)
            payload = value['payload']
            if identity(payload) != value['sha256'] or payload['fingerprint'] != self.fingerprint or payload['start'] != start:
                raise ValueError('Batch checksum/identity mismatch')
            self._check(start, payload['rows'])
        except (KeyError, TypeError) as exc:
            raise ValueError('Corrupt batch receipt') from exc
        return payload

    def _check(self, start, rows):
        expected = self.expected(start)
        if len(rows) != len(expected) or any(any(row.get(k) != source[k] for k in ('sample_id', 'eval_id'))
                                             for row, source in zip(rows, expected)):
            raise ValueError('Batch sample IDs/order differ')
        policy = self.spec['stages']
        for row, source in zip(rows, expected):
            if 'quota' in row:
                raise ValueError('Prediction rows must not contain a quota field')
            if row.get('reference') != source['answer']:
                raise ValueError('Prediction reference differs from prepared answer')
            if row.get('question') != source['question']:
                raise ValueError('Prediction question differs from prepared input')
            ids = row.get('generated_ids')
            if (not isinstance(ids, list) or not ids or any(type(x) is not int for x in ids)
                    or len(ids) > MAX_NEW_TOKENS):
                raise ValueError('Invalid generated IDs')
            if row.get('generated_length') != len(ids):
                raise ValueError('Generated length mismatch')
            if EOS in ids and (ids[-1] != EOS or ids.count(EOS) != 1):
                raise ValueError('Tokens after EOS')
            if row.get('stop_reason') != ('eos' if ids[-1] == EOS else 'length'):
                raise ValueError('Invalid stop reason')
            if not isinstance(row.get('prediction'), str):
                raise ValueError('Malformed prediction text')
            stages = row.get('stages')
            if not isinstance(stages, list) or len(stages) != len(policy):
                raise ValueError('Stage selections missing')
            previous = set(range(VISUAL))
            for stage, wanted in zip(stages, policy):
                indices, counts = stage.get('indices'), stage.get('camera_counts')
                if stage.get('before') != wanted['before'] or stage.get('keep') != wanted['keep']:
                    raise ValueError('Stage policy mismatch')
                if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                        or indices != sorted(set(indices)) or len(indices) != wanted['keep']
                        or not set(indices) <= previous):
                    raise ValueError('Stage indices mismatch')
                if counts != [sum(i // (VISUAL // 6) == c for i in indices) for c in range(6)]:
                    raise ValueError('Stage camera counts mismatch')
                previous = set(indices)

    def commit(self, start, rows, receipt):
        self._check(start, rows)
        if self.load(start) is not None:
            raise ValueError('Batch already committed')
        payload = dict(fingerprint=self.fingerprint, start=start, rows=rows, receipt=receipt)
        atomic_json(self.folder / 'batches' / f'{start:06d}.json', dict(payload=payload, sha256=identity(payload)))

    def pending(self):
        return [start for start in range(0, self.count, self.batch) if self.load(start) is None]

    def complete_rows(self):
        result = []
        for start in range(0, self.count, self.batch):
            value = self.load(start)
            if value is None:
                raise ValueError(f'Incomplete config {self.method}, batch {start}')
            result.extend(value['rows'])
        return result

    def is_complete(self):
        """True only for a finalized config whose files still verify."""
        if not (self.folder / 'complete.json').exists():
            return False
        self.finalized_rows()
        return True

    def finalize(self):
        """Write predictions.jsonl (scoring fields only), stages.jsonl and complete.json once every batch exists."""
        if (self.folder / 'complete.json').exists():
            return self.finalized_rows()
        rows = self.complete_rows()
        atomic_jsonl(self.folder / 'predictions.jsonl', [_project(r) for r in rows])
        atomic_jsonl(self.folder / 'stages.jsonl',
                     [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], stages=r['stages']) for r in rows])
        atomic_json(self.folder / 'complete.json', dict(
            fingerprint=self.fingerprint, count=len(rows),
            predictions_sha256=digest(self.folder / 'predictions.jsonl'),
            stages_sha256=digest(self.folder / 'stages.jsonl')))
        return self.finalized_rows()

    def finalized_rows(self):
        """Verified rows with their stages merged back (the portable export holds both files)."""
        meta = read_json(self.folder / 'complete.json')
        predictions_path, stages_path = self.folder / 'predictions.jsonl', self.folder / 'stages.jsonl'
        if meta['fingerprint'] != self.fingerprint or digest(predictions_path) != meta['predictions_sha256']:
            raise ValueError('Final predictions checksum/identity mismatch')
        if digest(stages_path) != meta['stages_sha256']:
            raise ValueError('Final stages checksum mismatch')
        predictions, stages = read_jsonl(predictions_path), read_jsonl(stages_path)
        if len(predictions) != self.count or meta['count'] != self.count or len(stages) != self.count:
            raise ValueError('Final coverage differs')
        rows = []
        for prediction, stage in zip(predictions, stages):
            if (prediction['sample_id'], prediction['eval_id']) != (stage['sample_id'], stage['eval_id']):
                raise ValueError('Final stages differ from predictions')
            rows.append(dict(prediction, stages=stage['stages']))
        for start in range(0, self.count, self.batch):
            self._check(start, rows[start:start + self.batch])
        if (self.folder / 'batches').exists() and rows != [_project(r) | dict(stages=r['stages']) for r in self.complete_rows()]:
            raise ValueError('Final predictions differ from committed batches')
        return rows
