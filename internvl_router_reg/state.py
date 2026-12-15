"""Run identity of the regression router (stored beside the base router run) and its execution identity."""
from pathlib import Path
from internvl_benchmark.store import digest, identity, read_json
from internvl_router import state as base_state
from .config import SCHEMA


def execution_identity(stage):
    """The base router's source digests (train/benchmark) plus every internvl_router_reg source file."""
    base = base_state.execution_identity(stage)
    root = Path(__file__).resolve().parents[1]
    own = {f'internvl_router_reg/{p.name}': digest(p) for p in sorted((root / 'internvl_router_reg').glob('*.py'))}
    return dict(sources=dict(base['sources'], **own), versions=base['versions'])


def read_reg_run(path, *, check_execution=False, stage=None):
    root = Path(path)
    root = root.parent if root.name == 'reg_run.json' else root
    run = read_json(root / 'reg_run.json')
    if run.get('schema') != SCHEMA:
        raise ValueError('Not a regression-router run; choose a new OUTPUT')
    if identity({k: v for k, v in run.items() if k != 'fingerprint'}) != run.get('fingerprint'):
        raise ValueError('Run identity mismatch')
    for name, checksum in run.get('files', {}).items():
        file = (root / name).resolve()
        if not file.is_relative_to(root.resolve()) or digest(file) != checksum:
            raise ValueError('Run input checksum mismatch: ' + name)
    base = base_state.read_run(root)
    if base['fingerprint'] != run['base_fingerprint']:
        raise ValueError('The prepared base run changed; choose a new OUTPUT')
    if check_execution:
        for name in ((stage,) if stage else ('train', 'benchmark')):
            if run['execution'][name] != execution_identity(name):
                raise ValueError(f'{name} code/libraries changed since prepare; choose a new OUTPUT')
    return run
