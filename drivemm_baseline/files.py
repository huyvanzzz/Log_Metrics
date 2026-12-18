"""Small JSON helpers: atomic write that also creates the folder."""
from pathlib import Path

from internvl_benchmark.cache import _json, _read


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _json(path, value)


def read_json(path):
    return _read(path)
