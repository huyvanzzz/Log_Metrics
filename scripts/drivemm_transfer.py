"""Standard-library snapshot protocol for the Colab worker and Windows reader."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

REPORTS = ('run.json', 'calibration.json', 'resources.json', 'predictions.jsonl', 'metrics.json')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_config(raw):
    config = json.loads(raw)
    identity = config['identity']
    if not identity.get('capture') or digest(json.dumps(identity, sort_keys=True, separators=(',', ':'),
                                                       allow_nan=False).encode()) != config['fingerprint']:
        raise ValueError('Invalid attention run identity')
    return config


def check_receipt(config, name, raw):
    data = json.loads(raw)
    checksum = data.pop('sha256')
    actual = digest(json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                               allow_nan=False).encode())
    if checksum != actual or data['fingerprint'] != config['fingerprint']:
        raise ValueError(f'Receipt checksum or run mismatch: {name}')
    rows = data['records']
    start = min(row['eval_id'] for row in rows)
    if name != f'{start:06d}-{len(rows)}-{checksum[:8]}.json':
        raise ValueError('Invalid receipt name')
    info = rows[0]['attention']
    if info['file'] != f'{start:06d}-{len(rows)}.npz':
        raise ValueError('Invalid attention filename')
    for index, row in enumerate(rows):
        e = row['eval_id']
        if (not 0 <= e < len(config['sample_ids']) or row['sample_id'] != config['sample_ids'][e]
                or config['frame_of'][str(e)] != data['frame'] or row['attention'] != dict(info, row=index)):
            raise ValueError(f'Invalid question mapping: {name}')
    return rows, info


def check_blob(info, payload):
    if len(payload) != info['bytes'] or digest(payload) != info['sha256']:
        raise ValueError(f"Invalid attention checksum: {info['file']}")


def snapshot(root, known, target, limit=24 * 1024 ** 2):
    """Only a published receipt makes the corresponding NPZ eligible for transfer."""
    config = read_config((root / 'run.json').read_bytes())
    pending = sorted(p for p in (root / 'receipts').glob('*.json') if p.name not in known)
    size = 0
    with ZipFile(target, 'w') as archive:
        for path in pending:
            raw = path.read_bytes()
            _, info = check_receipt(config, path.name, raw)
            if size and size + info['bytes'] > limit:
                break
            payload = (root / 'attention' / info['file']).read_bytes()
            check_blob(info, payload)
            archive.writestr('attention/' + info['file'], payload)
            archive.writestr('receipts/' + path.name, raw)
            size += len(payload)
        else:
            if (root / 'metrics.json').is_file():
                for name in ('predictions.jsonl', 'metrics.json'):
                    archive.write(root / name, name, compress_type=ZIP_DEFLATED)
        for name in ('run.json', 'calibration.json', 'resources.json'):
            if (root / name).exists():
                archive.write(root / name, name, compress_type=ZIP_DEFLATED)
    return digest(target.read_bytes())


def batches(archive, config):
    for member in archive.namelist():
        if not member.startswith('receipts/'):
            continue
        name = member.removeprefix('receipts/')
        raw = archive.read(member)
        rows, info = check_receipt(config, name, raw)
        payload = archive.read('attention/' + info['file'])
        check_blob(info, payload)
        yield name, raw, rows, info, payload


def restore(root, bundle):
    """Replay to a prepared, idle run. Publish the receipt last. Never replace a conflicting file."""
    config = read_config((root / 'run.json').read_bytes())
    used = {}
    for path in (root / 'receipts').glob('*.json'):
        rows, _ = check_receipt(config, path.name, path.read_bytes())
        used.update({r['eval_id']: path.name for r in rows})
    with ZipFile(bundle) as archive:
        for name, raw, rows, info, payload in batches(archive, config):
            if any(used.get(row['eval_id'], name) != name for row in rows):
                raise ValueError('Conflicting remote batch')
            for path, value in [(root / 'attention' / info['file'], payload), (root / 'receipts' / name, raw)]:
                if path.exists():
                    if path.read_bytes() != value:
                        raise ValueError(f'Conflicting file: {path}')
                else:
                    path.parent.mkdir(exist_ok=True)
                    temp = path.with_suffix('.restore')
                    temp.write_bytes(value)
                    temp.replace(path)
            used.update({r['eval_id']: name for r in rows})


def run_directory(output):
    execution = json.loads((output / 'execution.json').read_bytes())
    root = Path(execution['drive']).resolve()
    if not root.is_relative_to('/content') or not (root / 'run.json').is_file():
        raise ValueError('Missing prepared Colab run')
    return root
