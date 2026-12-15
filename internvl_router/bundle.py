"""One ZIP with results and checkpoints. Heavy, re-creatable artifacts are deliberately left out."""
import hashlib
import os
from pathlib import Path
import zipfile
from internvl_benchmark.store import atomic_json

NAME = 'internvl_router_results.zip'
# Re-creatable or huge: pooled features, embedding subset, Sum24 scores/ranking, caches, locks and temporaries.
SKIP_NAMES = {'pooled.npy', 'embedding.npy', 'order.npy', 'attention.npy'}
SKIP_DIRS = {'prompt', 'sources', 'shared_models'}


def collect(root):
    root = Path(root).resolve()
    files = []
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if not path.is_file() or path.name == NAME or path.name.endswith(('.lock', '.tmp', '.sha256.json')):
            continue
        if path.name in SKIP_NAMES or SKIP_DIRS & set(relative.parts):
            continue
        files.append(path)
    return files


def make_bundle(root):
    """Write OUTPUT/internvl_router_results.zip (temp + replace) and a sha256 sidecar. Safe to call at any time."""
    root = Path(root).resolve()
    target = root / NAME
    temporary = target.with_name(NAME + '.tmp')
    files = collect(root)
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    with temporary.open('r+b') as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    atomic_json(root / (NAME + '.sha256.json'), dict(name=NAME, sha256=digest.hexdigest(), files=len(files), bytes=target.stat().st_size))
    return target
