"""Import the byte-exact official DriveMM vision/projector modules without importing the whole `llava` package."""
import importlib
from pathlib import Path
import sys
import types

from .sources import VENDORED, sha256

VENDOR = Path(__file__).resolve().parent / 'vendor'


def verify_vendor():
    """Every vendored file must still be the exact bytes of the official commit."""
    for name, (_, digest) in VENDORED.items():
        if sha256(VENDOR / name) != digest:
            raise RuntimeError(f'drivemm_cache/vendor/{name} differs from the official DriveMM source')


def _stub_llava_utils():
    """siglip_encoder.py imports `llava.utils.rank0_print`; give it that one function only when real llava is absent.

    Returns the names added to sys.modules so they can be removed again (the parity notebook imports the real llava).
    """
    try:
        importlib.import_module('llava.utils')
        return []
    except ImportError:
        pass
    added = []
    if 'llava' not in sys.modules:
        package = types.ModuleType('llava')
        package.__path__ = []
        sys.modules['llava'] = package
        added.append('llava')
    utils = types.ModuleType('llava.utils')
    utils.rank0_print = print
    sys.modules['llava.utils'] = utils
    added.append('llava.utils')
    return added


def load():
    """Return (siglip_encoder module, projector builder module) from drivemm_cache/vendor."""
    verify_vendor()
    added = _stub_llava_utils()
    try:
        siglip = importlib.import_module('drivemm_cache.vendor.siglip_encoder')
        builder = importlib.import_module('drivemm_cache.vendor.builder')
    finally:
        for name in added:
            sys.modules.pop(name, None)
    return siglip, builder
