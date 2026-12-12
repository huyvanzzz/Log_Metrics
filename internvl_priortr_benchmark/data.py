"""Read internvl_priortr_scores exports (signed float16 priortr_s) and derive deterministic Top-K selections."""
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, digest, read_json
from .config import COUNT, LAYERS, SCORE_METRIC, VISUAL, config_name

EXPORT_SCHEMA = 'internvl-priortr-scores-v1'


def _is_export_dir(folder, metric=SCORE_METRIC):
    folder = Path(folder)
    return (folder / f'{metric}.npy').is_file() and (folder / 'manifest.json').is_file()


def _resolve_dir(path, metric=SCORE_METRIC):
    p = Path(path)
    for candidate in (p, p / 'export'):
        if _is_export_dir(candidate, metric):
            return candidate.resolve()
    raise ValueError(f'{path} is not a PriorTR export (needs {metric}.npy + manifest.json, directly or under export/)')


def _extract_zip(zip_path, extract_root=None, metric=SCORE_METRIC):
    zip_path = Path(zip_path)
    base = Path(extract_root) if extract_root else Path(tempfile.gettempdir()) / 'priortr_score_cache'
    target = base / digest(zip_path)[:16]
    if _is_export_dir(target, metric):
        return target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for wanted in (f'{metric}.npy', 'manifest.json'):
            member = next((n for n in (f'export/{wanted}', wanted) if n in names), None)
            if member is None:
                raise ValueError(f'{zip_path.name} does not contain {wanted}')
            fd, temporary = tempfile.mkstemp(dir=target, suffix='.tmp')
            try:
                with os.fdopen(fd, 'wb') as out, archive.open(member) as src:
                    while block := src.read(4 * 1024 ** 2):
                        out.write(block)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temporary, target / wanted)
            finally:
                Path(temporary).unlink(missing_ok=True)
    return target.resolve()


def find_score_export(path='', *, extract_root=None, metric=SCORE_METRIC):
    if path:
        p = Path(path)
        if p.is_file() and p.suffix.lower() == '.zip':
            return _extract_zip(p, extract_root, metric)
        if p.is_dir():
            return _resolve_dir(p, metric)
        raise ValueError(f'SCORE_INPUT does not exist: {path}')
    roots = [Path('/kaggle/input'), Path('/kaggle/working/internvl_priortr_full_test')]
    found = set()
    for root in roots:
        if not root.exists():
            continue
        for file in root.rglob(f'{metric}.npy'):
            folder = file.parent
            if not (folder / 'manifest.json').is_file():
                continue
            try:
                if read_json(folder / 'manifest.json').get('schema') == EXPORT_SCHEMA:
                    found.add(folder.resolve())
            except (OSError, ValueError):
                continue
    if not found:
        for root in roots:
            if root.exists():
                for archive in root.rglob('priortr_exports.zip'):
                    found.add(archive.resolve())
    if len(found) != 1:
        raise ValueError(f'Found {len(found)} PriorTR score exports; set SCORE_INPUT explicitly')
    item = found.pop()
    return _extract_zip(item, extract_root, metric) if item.is_file() else item


class ScoreExport:
    def __init__(self, path, manifest, array, score_sha256, metric):
        self.path = Path(path)
        self.manifest = manifest
        self.array = array
        self.score_sha256 = score_sha256
        self.metric = metric

    @property
    def metadata(self):
        return self.manifest.get('metadata', {})

    @property
    def measurement(self):
        return self.metadata.get('measurement', {})


def open_score_export(path, *, expected_count=COUNT, metric=SCORE_METRIC, progress=False):
    root = _resolve_dir(path, metric)
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema') != EXPORT_SCHEMA:
        raise ValueError('Not an internvl-priortr-scores-v1 export')
    if (manifest.get('count') != expected_count or manifest.get('shape') != [expected_count, LAYERS, VISUAL]
            or manifest.get('dtype') != 'float16'):
        raise ValueError('PriorTR export count/shape/dtype differs from the full-test contract')
    filename = manifest.get('files', {}).get(metric)
    if not filename or not (root / filename).is_file():
        raise ValueError(f'Export manifest does not provide {metric}')
    expected = manifest.get('sha256', {}).get(f'export/{filename}') or manifest.get('sha256', {}).get(filename)
    actual = digest(root / filename, progress=progress)
    if not expected or actual != expected:
        raise ValueError(f'{filename} checksum differs from export manifest')
    array = np.load(root / filename, mmap_mode='r', allow_pickle=False)
    if array.shape != (expected_count, LAYERS, VISUAL) or array.dtype != np.float16:
        raise ValueError('Score array shape/dtype mismatch')
    ids = manifest.get('sample_ids', [])
    if len(ids) != expected_count or len(set(ids)) != expected_count:
        raise ValueError('Export sample_ids must contain unique entries for every test sample')
    # Signed V-information: only finiteness is required (negative values are valid).
    for start in tqdm(range(0, expected_count, 256), desc='Validate scores', unit='block', disable=not progress):
        if not np.isfinite(np.asarray(array[start:start + 256])).all():
            raise ValueError('Nonfinite PriorTR scores')
    return ScoreExport(root, manifest, array, actual, metric)


def topk_indices_signed(values, k):
    a = np.asarray(values, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != VISUAL or type(k) is not int or not 1 <= k <= VISUAL or not np.isfinite(a).all():
        raise ValueError('Expected finite [N, 1536] scores and integer 1 <= K <= 1536')
    return np.sort(np.argsort(-a, axis=1, kind='stable')[:, :k], axis=1).astype(np.uint16)


def align_rows(rows, manifest):
    ids = manifest['sample_ids']
    if len(rows) != len(ids):
        raise ValueError('Prepared rows differ in count from the score export')
    for i, row in enumerate(rows):
        if row.get('eval_id') != i or row.get('sample_id') != ids[i]:
            raise ValueError(f'Prepared row {i} differs from score export order')


def _policy(export, layer, k):
    return dict(metric=export.metric, layer=layer, k=k, export_fingerprint=export.manifest['fingerprint'],
                score_sha256=export.score_sha256, method='global_stable_descending_signed_score_then_source_order')


def read_selection(folder, count, k):
    folder = Path(folder)
    meta = read_json(folder / 'selection.json')
    path = folder / 'selection.npy'
    if digest(path) != meta['sha256']:
        raise ValueError('Selection checksum mismatch')
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.shape != (count, k) or a.dtype != np.uint16 or (a >= VISUAL).any() or (np.diff(a.astype(np.int32), axis=1) <= 0).any():
        raise ValueError('Selection geometry/order differs')
    return a


def save_selection(root, export, layer, k, block_size=256):
    folder = Path(root) / 'configs' / config_name(layer, k)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'selection.npy'
    receipt = folder / 'selection.json'
    policy = _policy(export, layer, k)
    count = export.array.shape[0]
    if receipt.exists():
        old = read_json(receipt)
        if old['policy'] != policy:
            raise ValueError('Selection identity mismatch; choose a new OUTPUT')
        read_selection(folder, count, k)
        return old
    fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(count, k))
        for start in tqdm(range(0, count, block_size), desc=f'Top-{k} layer {layer}', unit='block'):
            out[start:start + block_size] = topk_indices_signed(export.array[start:start + block_size, layer, :], k)
        out.flush()
        del out
        with open(name, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    value = dict(policy=policy, shape=[count, k], dtype='uint16', sha256=digest(path))
    atomic_json(receipt, value)
    return value
