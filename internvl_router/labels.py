"""Router targets from the measured NLL table: loading, joining, labels and degradation metrics."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import numpy as np
from .config import (CAMERA_KEYS, K_VALUES, NUM_CLASSES, ROUTER_NLL_COUNT, ROUTER_NLL_SHA256, validate_tau)


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def canonical_sha256(path):
    """sha256 of the file with CRLF read as LF: git normalises line endings, so a Windows checkout and the Kaggle clone
    hold the same JSON with different bytes. Only line endings are ignored; every other byte must match."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def _frame_key(paths):
    # Same bytes as internvl_benchmark.cache.frame_key; kept local so labels stay torch/tqdm-free.
    values = []
    for raw in paths:
        raw = str(raw).replace('\\', '/')
        path = PurePosixPath(raw)
        if path.is_absolute() or '..' in path.parts or ':' in raw:
            raise ValueError('Unsafe image path')
        values.append(path.as_posix())
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def camera_frame_key(cameras):
    """frame_key for a router-table camera dict keyed CAM_FRONT... in the canonical camera order."""
    return _frame_key([cameras[raw] for _, raw in CAMERA_KEYS])


def _front_info(path):
    name = PurePosixPath(str(path).replace('\\', '/')).name
    parts = name.rsplit('.', 1)[0].split('__')
    if len(parts) != 3 or not parts[2].isdigit():
        raise ValueError(f'Unexpected camera filename: {name}')
    return parts[0], int(parts[2])


def read_table(path, *, expected_sha=ROUTER_NLL_SHA256, expected_count=ROUTER_NLL_COUNT):
    """Read router_nll.json -> list of records. Hash and count are pinned; tests pass None."""
    path = Path(path)
    digest = canonical_sha256(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError('router_nll.json differs from the pinned file')
    data = json.loads(path.read_text(encoding='utf-8'))
    if expected_count is not None and len(data) != expected_count:
        raise ValueError('router_nll.json row count differs from the pinned table')
    columns = [f'nll_{k}' for k in K_VALUES]
    records = []
    for i, item in enumerate(data):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f'Row {i} is not a [qa, cameras] pair')
        qa, cams = item
        missing = [c for c in columns + ['nll_ref', 'Q', 'A', 'question_type'] if c not in qa]
        if missing or any(raw not in cams for _, raw in CAMERA_KEYS):
            raise ValueError(f'Row {i} lacks required fields: {missing}')
        nll = np.array([qa[c] for c in columns], dtype=np.float64)
        ref = float(qa['nll_ref'])
        if not np.isfinite(nll).all() or not math.isfinite(ref):
            raise ValueError(f'Row {i} has non-finite NLL')
        log, stamp = _front_info(cams['CAM_FRONT'])
        records.append(dict(index=i, question=qa['Q'], answer=qa['A'], qtype=qa['question_type'], nll=nll, ref=ref,
                            camera_paths={name: cams[raw] for name, raw in CAMERA_KEYS},
                            frame_key=camera_frame_key(cams), log=log, timestamp=stamp))
    return dict(records=records, sha256=digest)


def nll_matrix(records):
    return np.stack([r['nll'] for r in records]), np.array([r['ref'] for r in records], dtype=np.float64)


def delta_matrix(records):
    nll, ref = nll_matrix(records)
    return nll - ref[:, None]


def first_pass_labels(delta, tau):
    """Smallest class whose Confidence Ratio exp(-dNLL) >= tau; class 6 (K=512) if none passes."""
    tau = validate_tau(tau)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != NUM_CLASSES:
        raise ValueError('delta must be [N, 7]')
    passed = delta <= -math.log(tau)
    return np.where(passed.any(1), passed.argmax(1), NUM_CLASSES - 1).astype(np.int64)


def failure_mask(delta, tau):
    return ~(np.asarray(delta) <= -math.log(validate_tau(tau))).any(1)


def degradation(delta):
    """1 - min(R, 1) with R = exp(-dNLL): the relative likelihood lost by pruning."""
    return 1.0 - np.minimum(np.exp(-np.asarray(delta, dtype=np.float64)), 1.0)


def cvar(values, fraction=0.05):
    values = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    if not len(values):
        return float('nan')
    return float(values[:max(1, int(len(values) * fraction))].mean())


def k_of(classes):
    return np.asarray(K_VALUES)[np.asarray(classes, dtype=np.int64)]


def attach_prepared(records, prepared_rows, *, split='train'):
    """Join each table row to its prepared row by (frame_key, Q, A); first prepared row wins."""
    wanted = {}
    for i, row in enumerate(prepared_rows):
        if row.get('split', split) != split:
            raise ValueError('Prepared row is not in the requested split')
        key = (_frame_key([row['camera_paths'][name] for name, _ in CAMERA_KEYS]), row['question'], row['answer'])
        wanted.setdefault(key, i)
    out = []
    duplicate = 0
    seen = set()
    for r in records:
        key = (r['frame_key'], r['question'], r['answer'])
        if key not in wanted:
            raise ValueError(f'Router row {r["index"]} has no prepared {split} row')
        if key in seen:
            duplicate += 1
        seen.add(key)
        out.append(wanted[key])
    return np.array(out, dtype=np.int64), duplicate
