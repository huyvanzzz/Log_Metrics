"""Verified optimizer-boundary checkpoints; Drive completion is published last."""
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from internvl_benchmark.store import atomic_json, digest, read_json


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Resume CUDA RNG device count differs')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def verify_checkpoint(path, *, fingerprint):
    path = Path(path)
    marker = path/'complete.json'
    if not marker.is_file():
        raise ValueError(f'Incomplete checkpoint: {path}')
    manifest = read_json(marker)
    if manifest['fingerprint'] != fingerprint:
        raise ValueError('Checkpoint identity mismatch')
    for relative, checksum in manifest['files'].items():
        file = (path/relative).resolve()
        if not file.is_relative_to(path.resolve()) or not file.is_file() or digest(file) != checksum:
            raise ValueError(f'Checkpoint checksum mismatch: {relative}')
    if 'state.pt' not in manifest['files'] or not any(k.startswith('adapter/') for k in manifest['files']):
        raise ValueError('Checkpoint lacks optimizer state or adapter')
    return manifest


def latest_checkpoint(root, *, fingerprint):
    root = Path(root)
    candidates = sorted(root.glob('checkpoint-*'), reverse=True)
    failures = []
    for path in candidates:
        if not (path/'complete.json').exists():
            continue
        # A different run must not be silently skipped in favor of an older run.
        try:
            marker=read_json(path/'complete.json')
        except (ValueError,OSError) as exc:
            failures.append(f'{path}: {exc}')
            continue
        if marker.get('fingerprint') != fingerprint:
            raise ValueError('Checkpoint identity mismatch')
        try:
            verify_checkpoint(path, fingerprint=fingerprint)
            return path
        except (ValueError,OSError,KeyError) as exc:
            failures.append(str(exc))
    if failures:
        raise ValueError('No intact checkpoint remains: '+ '; '.join(failures))
    return None


def save_checkpoint(model, optimizer, scheduler, local_root, drive_root, *, state, fingerprint):
    local_root, drive_root = Path(local_root), Path(drive_root)
    local_root.mkdir(parents=True, exist_ok=True); drive_root.mkdir(parents=True, exist_ok=True)
    name = f"checkpoint-{state['step']:012d}-{time.time_ns()}"
    local = local_root/name; remote = drive_root/name
    with FileLock(str(local_root/'checkpoint.lock')):
        local.mkdir()
        model.save_pretrained(local/'adapter', safe_serialization=True,save_embedding_layers=False)
        payload = dict(training=state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                       rng=rng_state(), fingerprint=fingerprint)
        with (local/'state.pt').open('wb') as stream:
            torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
        files = {p.relative_to(local).as_posix():digest(p) for p in sorted(local.rglob('*')) if p.is_file()}
        manifest = dict(fingerprint=fingerprint, files=files, step=state['step'], created_at=time.time())
        atomic_json(local/'complete.json', manifest)
        if local.resolve() != remote.resolve():
            remote.mkdir()
            for relative in files:
                target = remote/relative; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local/relative, target)
                if digest(target) != files[relative]:
                    raise IOError(f'Drive checkpoint copy checksum failed: {target}')
            atomic_json(remote/'complete.json', manifest)
        verify_checkpoint(remote, fingerprint=fingerprint)
        atomic_json(drive_root/'latest.json', dict(path=name, fingerprint=fingerprint))
        # Only prune verified checkpoints from this run after a successful durable copy.
        for base in {local_root.resolve(), drive_root.resolve()}:
            complete=[]
            for p in sorted(base.glob('checkpoint-*'),reverse=True):
                try:
                    verify_checkpoint(p,fingerprint=fingerprint)
                    complete.append(p)
                except (ValueError,OSError,KeyError):
                    continue
            for old in complete[2:]:
                if old.resolve().parent != base:
                    raise ValueError('Checkpoint cleanup escaped output directory')
                shutil.rmtree(old)
    return remote


def restore_checkpoint(path, model, optimizer, scheduler, *, fingerprint, adapter_loader=None):
    path = Path(path)
    verify_checkpoint(path, fingerprint=fingerprint)
    # Only trusted checkpoints created by this workflow; hashes are verified before unpickling.
    payload = torch.load(path/'state.pt', map_location='cpu', weights_only=False)
    if payload['fingerprint'] != fingerprint:
        raise ValueError('Checkpoint state identity mismatch')
    if adapter_loader is None:
        from peft import set_peft_model_state_dict,get_peft_model_state_dict
        from safetensors.torch import load_file
        weights=load_file(str(path/'adapter'/'adapter_model.safetensors'))
        expected=get_peft_model_state_dict(model,save_embedding_layers=False)
        if set(weights)!=set(expected) or any(weights[k].shape!=expected[k].shape for k in expected):
            raise ValueError('Checkpoint adapter keys/shapes do not match the current model')
        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys:
            raise ValueError(f'Unexpected adapter keys: {result.unexpected_keys}')
    else:
        adapter_loader(model, path/'adapter')
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload['training']


def save_best_adapter(model, root, *, fingerprint, epoch, validation_loss):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    name = f'best-{epoch:03d}-{time.time_ns()}'
    target = root/name; model.save_pretrained(target, safe_serialization=True,save_embedding_layers=False)
    files = {p.relative_to(target).as_posix():digest(p) for p in target.rglob('*') if p.is_file()}
    atomic_json(target/'complete.json', dict(fingerprint=fingerprint,files=files,
                epoch=epoch,validation_loss=validation_loss))
    # Read back before updating the pointer. Older best remains usable on interrupted writes.
    for relative, checksum in files.items():
        if digest(target/relative) != checksum:
            raise IOError('Best adapter copy checksum failed')
    atomic_json(root/'best.json', dict(path=name,fingerprint=fingerprint,validation_loss=validation_loss))
    return target
