"""Run identity, execution identity and durable per-batch benchmark journals."""
import importlib.metadata
from pathlib import Path
from internvl_benchmark.store import atomic_json, digest, identity, read_json, read_jsonl
from .config import SCHEMA


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def execution_identity(stage):
    """Digest of every source file whose behaviour the stage depends on, plus library versions."""
    root = Path(__file__).resolve().parents[1]
    package = sorted(p.name for p in (root / 'internvl_router').glob('*.py'))
    names = [f'internvl_router/{n}' for n in package]
    if stage == 'benchmark':
        names += ['internvl_sum24/benchmark.py', 'internvl_sum24/preflight.py', 'internvl_sum24/data.py',
                  'internvl_benchmark/adapter.py', 'internvl_benchmark/preflight.py', 'internvl_benchmark/cache.py',
                  'internvl_topk_benchmark/config.py', 'internvl_analysis/checkpoint.py', 'internvl_analysis/merge_worker.py']
    elif stage != 'train':
        raise ValueError('Unknown stage')
    names = [n for n in names if (root / n).exists()]
    return dict(sources={n: digest(root / n) for n in names},
                versions={n: _version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')})


def read_run(path, *, check_execution=False, stage=None):
    root = Path(path)
    root = root.parent if root.name == 'run.json' else root
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA:
        raise ValueError('Not a router run; choose a new OUTPUT')
    if identity({k: v for k, v in run.items() if k != 'fingerprint'}) != run.get('fingerprint'):
        raise ValueError('Run identity mismatch')
    for name, checksum in run.get('files', {}).items():
        file = (root / name).resolve()
        if not file.is_relative_to(root.resolve()) or digest(file) != checksum:
            raise ValueError('Run input checksum mismatch: ' + name)
    if check_execution:
        for name in ((stage,) if stage else ('train', 'benchmark')):
            if run['execution'][name] != execution_identity(name):
                raise ValueError(f'{name} code/libraries changed since prepare; choose a new OUTPUT')
    return run


class BenchmarkStore:
    """Per-batch atomic commits keyed by planned batch id; batches hold same-K rows (any eval ids)."""

    def __init__(self, root, run, name, plan):
        if name not in run['identities']['benchmark']:
            raise ValueError('Unknown benchmark configuration')
        self.root, self.name = Path(root), name
        self.folder = self.root / 'benchmark' / name
        # The journal is bound to the exact K arrays/ranking the router produced, not only to the run.
        selection = read_json(self.root / 'selection' / 'selection.json')['files']
        self.fingerprint = identity(dict(config=run['identities']['benchmark'][name], order=selection['order.npy'],
                                         k=selection[f'k_{name}.npy']))
        self.rows = read_jsonl(self.root / 'inputs.jsonl')
        self.plan = plan

    def _expected(self, batch):
        if type(batch) is not int or not 0 <= batch < len(self.plan):
            raise ValueError('Invalid batch id')
        return [self.rows[i] for i in self.plan[batch]]

    def _check(self, batch, records):
        expected = self._expected(batch)
        if len(records) != len(expected) or any(any(r.get(k) != s[k] for k in ('sample_id', 'eval_id')) for r, s in zip(records, expected)):
            raise ValueError('Benchmark sample membership/order mismatch')
        for source, row in zip(expected, records):
            if row.get('reference') != source['answer']:
                raise ValueError('Reference differs from prepared answer')

    def load(self, batch):
        path = self.folder / 'batches' / f'{batch:06d}.json'
        if not path.exists():
            return None
        try:
            saved = read_json(path)
            payload = saved['payload']
            if identity(payload) != saved['sha256'] or payload['fingerprint'] != self.fingerprint or payload['batch'] != batch:
                raise ValueError('Benchmark batch checksum/identity mismatch')
            self._check(batch, payload['rows'])
            return payload
        except (KeyError, TypeError) as exc:
            raise ValueError('Malformed benchmark commit') from exc

    def commit(self, batch, records, timing):
        self._check(batch, records)
        if self.load(batch) is not None:
            raise ValueError('Benchmark batch already committed')
        value = dict(fingerprint=self.fingerprint, batch=batch, rows=records, timing=timing)
        atomic_json(self.folder / 'batches' / f'{batch:06d}.json', dict(payload=value, sha256=identity(value)))

    def committed_rows(self):
        return sum(len(p['rows']) for b in range(len(self.plan)) if (p := self.load(b)) is not None)

    def complete_rows(self):
        records = []
        for batch in range(len(self.plan)):
            saved = self.load(batch)
            if saved is None:
                raise ValueError(f'Incomplete {self.name} batch {batch}')
            records.extend(saved['rows'])
        return sorted(records, key=lambda r: r['eval_id'])

    def finalized_rows(self):
        receipt = read_json(self.folder / 'complete.json')
        path = self.folder / 'predictions.jsonl'
        if receipt['fingerprint'] != self.fingerprint or digest(path) != receipt['predictions_sha256']:
            raise ValueError('Completed benchmark checksum/identity mismatch')
        records = read_jsonl(path)
        if len(records) != len(self.rows) or receipt.get('count') != len(records):
            raise ValueError('Completed benchmark coverage mismatch')
        if [r['eval_id'] for r in records] != [r['eval_id'] for r in self.rows]:
            raise ValueError('Completed predictions are not in original eval order')
        if (self.folder / 'batches').exists() and records != self.complete_rows():
            raise ValueError('Completed predictions differ from journals')
        return records


def config_complete(root, run, name, plan):
    store = BenchmarkStore(root, run, name, plan)
    if not (store.folder / 'complete.json').exists():
        return False
    store.finalized_rows()
    return True
