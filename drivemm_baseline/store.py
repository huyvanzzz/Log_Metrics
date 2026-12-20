"""Run identity and per-batch prediction receipts on persistent storage (Drive); a rerun resumes from them."""
from pathlib import Path

from .files import read_json as _read, write_json as _json
from internvl_benchmark.store import identity
from drivemm_cache.cache import fingerprint


def init_run(drive, run_identity, **extra):
    """Create run.json, or reopen it when the identity is unchanged. `extra` (derived data) may be refreshed."""
    drive = Path(drive)
    drive.mkdir(parents=True, exist_ok=True)
    config = dict(identity=run_identity, fingerprint=fingerprint(run_identity), **extra)
    path = drive / 'run.json'
    if path.exists() and _read(path)['fingerprint'] != config['fingerprint']:
        raise ValueError(f'{path} belongs to a different run (model, cache, prompts or generation settings changed); '
                         'choose a new DRIVE_RUN folder')
    _json(path, config)
    return config


def read_run(drive):
    config = _read(Path(drive) / 'run.json')
    if config['fingerprint'] != fingerprint(config['identity']):
        raise ValueError('run.json fingerprint mismatch')
    return config


def commit(drive, config, frame, records, batch_size):
    """One durable receipt: records = [dict(eval_id, sample_id, prediction, new_tokens, finished)]."""
    body = dict(fingerprint=config['fingerprint'], frame=frame, batch_size=batch_size, records=records)
    body['sha256'] = identity(body)
    ids = [r['eval_id'] for r in records]
    _json(Path(drive) / 'receipts' / f'{min(ids):06d}-{len(ids)}-{body["sha256"][:8]}.json', body)


def committed(drive, config):
    """eval_id -> record for every valid receipt; foreign, corrupt or overlapping receipts are errors."""
    result = {}
    for path in sorted((Path(drive) / 'receipts').glob('*.json')):
        body = _read(path)
        checksum = body.pop('sha256')
        if identity(body) != checksum or body['fingerprint'] != config['fingerprint']:
            raise ValueError(f'Receipt checksum/identity mismatch: {path}')
        if config.get('identity', {}).get('capture'):
            info = body['records'][0]['attention']
            shard = Path(drive) / 'attention' / info['file']
            if not shard.is_file() or shard.stat().st_size != info['bytes']:
                raise ValueError(f'Missing or incomplete attention shard: {shard}')
        for record in body['records']:
            if record['eval_id'] in result:
                raise ValueError(f'Question {record["eval_id"]} is in two receipts')
            result[record['eval_id']] = dict(record, batch_size=body['batch_size'])
    return result
