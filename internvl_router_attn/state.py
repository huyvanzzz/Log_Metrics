"""Run identity of the export: what was measured, with which inputs and which code."""
from pathlib import Path
from internvl_benchmark.store import digest, identity, read_json
from .config import SCHEMA

CODE = ('internvl_analysis/collector.py', 'internvl_analysis/config.py', 'internvl_analysis/checkpoint.py', 'internvl_analysis/storage.py',
        'internvl_benchmark/adapter.py', 'internvl_benchmark/inputs.py', 'internvl_benchmark/cache.py')


def _version(name):
    try:
        import importlib.metadata
        return importlib.metadata.version(name)
    except Exception:
        return None


def execution_identity():
    """Digest of this package's sources and of the measurement code it calls, plus the library versions."""
    root = Path(__file__).resolve().parents[1]
    names = [f'internvl_router_attn/{p.name}' for p in sorted((root / 'internvl_router_attn').glob('*.py'))] + list(CODE)
    return dict(sources={n: digest(root / n) for n in names},
                versions={n: _version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')})


def read_attn_run(path, *, check_execution=False):
    root = Path(path)
    root = root.parent if root.name == 'run.json' else root
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA:
        raise ValueError('Not an attention-export run; choose a new OUTPUT')
    if identity({k: v for k, v in run.items() if k != 'fingerprint'}) != run.get('fingerprint'):
        raise ValueError('Run identity mismatch')
    for name, checksum in run['files'].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root.resolve()) or digest(file) != checksum:
            raise ValueError('Run input checksum mismatch: ' + name)
    if check_execution and run['execution'] != execution_identity():
        raise ValueError('Code/libraries changed since prepare; choose a new OUTPUT')
    return run
