"""Run identity (run.json) and execution identity of the adaptive-budget benchmark.

The legacy `internvl_router.state.read_run` only accepts its own schema, so this package keeps an equivalent reader for its
schema. `BenchmarkStore` itself is reused unchanged: it only needs `run['identities']['benchmark'][name]`."""
from pathlib import Path
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router import state as base_state
from .config import SCHEMA


def execution_identity(stage):
    """The base benchmark source digests (store, stage, sum24 generation/preflight, adapter, ...) plus this package's files."""
    if stage != 'benchmark':
        raise ValueError('Unknown stage')
    base = base_state.execution_identity('benchmark')
    root = Path(__file__).resolve().parents[1]
    own = {f'internvl_adaptive_budget/{p.name}': digest(p) for p in sorted((root / 'internvl_adaptive_budget').glob('*.py'))}
    return dict(sources=dict(base['sources'], **own), versions=base['versions'])


def write_adaptive_run(root, payload):
    """Add the fingerprint and write run.json once; a later different run in the same OUTPUT is refused."""
    root = Path(root)
    run = dict(payload)
    run.pop('fingerprint', None)
    run['fingerprint'] = identity(run)
    target = root / 'run.json'
    if target.exists():
        if read_json(target) != run:
            raise ValueError('Run semantic identity changed (inputs or code differ); choose a new OUTPUT')
    else:
        atomic_json(target, run)
    return run


def read_adaptive_run(path, *, check_execution=False, stage=None):
    root = Path(path)
    root = root.parent if root.name == 'run.json' else root
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA:
        raise ValueError('Not an adaptive-budget run; choose a new OUTPUT')
    if identity({k: v for k, v in run.items() if k != 'fingerprint'}) != run.get('fingerprint'):
        raise ValueError('Run identity mismatch')
    for name, checksum in run.get('files', {}).items():
        file = (root / name).resolve()
        if not file.is_relative_to(root.resolve()) or digest(file) != checksum:
            raise ValueError('Run input checksum mismatch: ' + name)
    if check_execution:
        for name in ((stage,) if stage else ('benchmark',)):
            if run['execution'][name] != execution_identity(name):
                raise ValueError(f'{name} code/libraries changed since prepare; choose a new OUTPUT')
    return run
