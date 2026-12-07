"""One persistent FP16 LLM per GPU; base and top_k share its lifetime."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid

from .runtime import (atomic_json, batch_directory, batch_plan, committed_batches,
                      identity, read_json, statuses, write_status, pid_alive)


def base_finished(states):
    return all(s.get('state') == 'done' or
               (s.get('state') == 'finished' and s.get('config') == 'base') or
               (s.get('config') == 'top_k' and s.get('state') in ('ready', 'running', 'finished'))
               for s in states)


def generate_for_config(adapter, tokenizer, batch, reader, name):
    from .adapter import generate_batch
    projected = [reader[row['feature_index']] for row in batch]
    return generate_batch(adapter, tokenizer, batch, projected, topk=name == 'top_k')


def write_receipt(config, category, rank, record, name=None):
    directory = Path(config['output']) / category
    if name is not None:
        directory = directory / name
    return atomic_json(directory / f'gpu{rank}.json', record)


def execute_config(config, rank, name, rows, generate, synchronize, progress=None, check_peer=None, gate=None):
    committed = committed_batches(config, rank, name, rows)
    done = {b['batch_index'] for b in committed}
    directory = Path(config['output']) / 'attempts' / name / f'gpu{rank}'
    previous = list(directory.glob('*.json'))
    attempt = dict(started_at=time.time(), finished_at=None, elapsed_seconds=None,
                   clean=not done and not previous, resumed=bool(done or previous))
    if gate is not None:
        attempt.update(controller_started_at=gate['started_at'],gate_workers=gate['workers'])
    attempt_path = directory / f'{time.time_ns()}.json'
    atomic_json(attempt_path, attempt)
    synchronize()
    start = time.perf_counter()
    for index, batch in enumerate(batch_plan(config, rank, rows)):
        if index in done:
            continue
        if check_peer is not None:
            check_peer()
        quota = max(r['quota'] for r in batch)
        if progress:
            progress(dict(state='running', config=name, batch_index=index, quota=quota,
                          batch_started_at=time.time(), committed_batches=len(committed),
                          committed_samples=sum(len(b['predictions']) for b in committed)))
        generated = generate(batch)
        if len(generated) != len(batch):
            raise ValueError('Generation returned wrong batch length')
        predictions = [dict(row_index=row['row_index'], sample_id=row['sample_id'],
                            prediction=value['prediction'], generated_ids=value['generated_ids'], quota=value['quota'])
                       for row, value in zip(batch, generated)]
        record = dict(fingerprint=config['fingerprint'], rank=rank, config=name,
                      batch_index=index, workload=quota, predictions=predictions)
        record['sha256'] = identity(record)
        path = batch_directory(config, rank, name) / f'{index:06d}.json'
        if path.exists():
            raise ValueError(f'Refusing to overwrite committed batch {path}')
        atomic_json(path, record)
        committed.append(record)
        if progress:
            progress(dict(state='running', config=name, batch_index=index, quota=quota,
                          committed_batches=len(committed),
                          committed_samples=sum(len(b['predictions']) for b in committed),
                          committed_workload=sum(b['workload'] for b in committed)))
    synchronize()
    attempt.update(elapsed_seconds=time.perf_counter() - start, finished_at=time.time())
    atomic_json(attempt_path, attempt)
    return attempt


def run(config_path, rank):
    from filelock import FileLock
    config = read_json(config_path)
    state = dict(state='loading', fixed_batch_size=16, pid=os.getpid(), attempt=uuid.uuid4().hex)
    stop = threading.Event()
    state_lock = threading.RLock()
    def update(value):
        with state_lock:
            if 'committed_workload' in value:
                state.setdefault('progress', {})[value['config']] = dict(samples=value['committed_samples'], workload=value['committed_workload'], batches=value['committed_batches'])
            state.update(value)
            write_status(config, rank, state.copy())
    def heartbeat():
        while not stop.wait(2):
            with state_lock:
                write_status(config, rank, state.copy())
    def check_peer():
        peer = statuses(config)[1-rank]
        if peer.get('state') == 'done':
            return
        if peer.get('state') == 'failed':
            raise RuntimeError(f"Peer worker failed: {peer.get('error')}")
        if peer and time.time() - peer.get('heartbeat', 0) > 120:
            raise RuntimeError('Peer heartbeat stale at barrier')
        if peer.get('pid') and not pid_alive(peer['pid']):
            raise RuntimeError('Peer worker exited at barrier')
    thread = threading.Thread(target=heartbeat, daemon=True)
    with FileLock(str(Path(config['output']) / f'gpu{rank}.lock'), timeout=0):
        update(state)
        thread.start()
        try:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            environment = dict(gpu=torch.cuda.get_device_name(0),
                               torch_version=torch.__version__, cuda_version=torch.version.cuda,
                               cudnn_version=torch.backends.cudnn.version(),
                               cpu_threads=torch.get_num_threads(),
                               cpu_interop_threads=torch.get_num_interop_threads())
            update(dict(environment=environment))
            from transformers import AutoTokenizer
            from .adapter import load_llm, build_adapter, generate_batch
            from .cache import open_cache
            from .preflight import numerical_preflight
            rows = [json.loads(line) for line in Path(config['artifacts']['inputs_file']).read_text(encoding='utf-8').splitlines()]
            progress = {}
            for name in config['configs']:
                saved = committed_batches(config, rank, name, rows)
                progress[name] = dict(samples=sum(len(b['predictions']) for b in saved),
                                      workload=sum(b['workload'] for b in saved), batches=len(saved))
            update(dict(progress=progress))
            reader = open_cache(config['cache_receipt'])
            model_dir = config['artifacts']['model_dir']
            load_start = time.perf_counter()
            native = load_llm(model_dir, 'cuda:0')
            adapter = build_adapter(native)
            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)
            load_seconds = time.perf_counter()-load_start
            update(dict(load_seconds=load_seconds, stage='numerical_preflight'))
            preflight_start = time.perf_counter()
            preflight_result = numerical_preflight(adapter, tokenizer, rows, reader,
                                                   progress=lambda stage:update(dict(stage=stage)))
            preflight_seconds = time.perf_counter()-preflight_start
            update(dict(preflight_seconds=preflight_seconds))
            write_receipt(config, 'preflight', rank, dict(preflight_result, environment=environment,
                          cpu_threads=1, load_seconds=load_seconds, elapsed_seconds=preflight_seconds))
            write_receipt(config, 'worker_load', rank, dict(environment=environment,
                          load_seconds=load_seconds, preflight_seconds=preflight_seconds))
            for name in config['configs']:
                batches = batch_plan(config, rank, rows)
                def generate(batch):
                    return generate_for_config(adapter, tokenizer, batch, reader, name)
                # Warm up a full scheduled batch before the controller's timed gate.
                warmup_start = time.perf_counter()
                update(dict(stage='warmup', config=name))
                complete = len(committed_batches(config, rank, name, rows)) == len(batches)
                if batches and not complete:
                    generate(batches[0])
                torch.cuda.synchronize()
                warmup_seconds = time.perf_counter()-warmup_start
                write_receipt(config, 'warmup', rank, dict(elapsed_seconds=warmup_seconds,
                              skipped_complete=complete), name=name)
                update(dict(state='ready', config=name, stage='generation', warmup_seconds=warmup_seconds))
                gate = Path(config['output']) / 'commands' / f'{name}.json'
                while not (gate.exists() and read_json(gate).get('workers', [None, None])[rank] == state['attempt']):
                    check_peer()
                    time.sleep(.25)
                if read_json(gate)['fingerprint'] != config['fingerprint']:
                    raise ValueError('Start gate fingerprint mismatch')
                torch.cuda.reset_peak_memory_stats()
                if not complete:
                    attempt = execute_config(config, rank, name, rows, generate, torch.cuda.synchronize, update,
                                             check_peer=check_peer,gate=read_json(gate))
                    atomic_json(Path(config['output']) / 'memory' / name / f'gpu{rank}.json',
                                dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                     fixed_batch_size=16))
                update(dict(state='finished', config=name))
                # Do not warm up top_k until every GPU has finished base.
                while name == 'base' and not base_finished(statuses(config)):
                    check_peer()
                    time.sleep(.25)
            update(dict(state='done'))
        except BaseException as exc:
            update(dict(state='failed', error=str(exc), traceback=traceback.format_exc()))
            traceback.print_exc()
            raise
        finally:
            stop.set()
            thread.join(timeout=3)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
