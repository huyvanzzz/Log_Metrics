"""Controller for 2-GPU full-test PriorTR score collection, resume, and finalization."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from filelock import FileLock

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .storage import METRICS, PRIORTR_EPS, finalize_priortr_exports, shard_indices

_PROCESSES = {}
IMG_END_TOKEN_ID = 92545
LAYERS = list(range(24))
VISUAL_TOKENS = 1536


def _sources() -> dict:
    root = Path(__file__).parent
    return {name: digest(root / name) for name in ('storage.py', 'worker.py', 'runtime.py', 'plotting.py')}


def _versions() -> dict:
    return {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'peft', 'safetensors')}


def resolve_mode(output, mode: str = 'auto') -> str:
    if mode not in ('auto', 'measure', 'resume', 'plot'):
        raise ValueError(f'Unknown RUN_MODE: {mode}')
    root = Path(output)
    if mode == 'auto':
        if (root / 'complete.json').exists():
            return 'plot'
        return 'resume' if (root / 'run.json').exists() else 'measure'
    if mode == 'plot' and not (root / 'complete.json').exists():
        raise ValueError('Plot mode requires completed results; run measure/finalize first.')
    return mode


def _enrich_priortr_positions(rows: list, tokenizer) -> list:
    """Attach verified img_end (</img>) and prior_pos (pure '\\n' at img_end + 1) to every row."""
    if tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
        raise ValueError('Unexpected </img> token ID')
    enriched = []
    for row in rows:
        ids = row['input_ids']
        img_end = int(row['image_positions'][-1]) + 1
        if img_end >= len(ids) or ids[img_end] != IMG_END_TOKEN_ID:
            raise ValueError(f'Row {row["eval_id"]}: expected </img> at {img_end}')
        prior_pos = img_end + 1
        if prior_pos >= len(ids) or tokenizer.decode([ids[prior_pos]]) != '\n':
            actual = tokenizer.decode([ids[prior_pos]]) if prior_pos < len(ids) else None
            raise ValueError(f'Row {row["eval_id"]}: expected pure newline at img_end + 1 ({prior_pos}), got {actual!r}')
        enriched.append(dict(row, img_end=img_end, prior_pos=prior_pos))
    return enriched


def prepare_run(
    output,
    *,
    adapter_repo: str = '',
    adapter_revision: str = 'main',
    projected_cache_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    mode: str = 'auto',
    source_identity: dict | None = None,
    batch_size: int = 8,
    query_chunk_size: int = 16,
) -> Path:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode)
    if resolved == 'plot':
        return root / 'run.json'

    from transformers import AutoTokenizer
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.checkpoint import prepare_model
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.artifacts import resolve_artifacts

    cache_dir = find_cache(projected_cache_input)
    artifacts = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=prepared_input)
    cache_receipt = validate_analysis_cache(cache_dir, model_identity=artifacts['model_identity'])

    merged_dir = ''
    model_meta = dict(base=artifacts['model_identity'], adapter=None)
    if adapter_repo:
        from internvl_analysis.checkpoint import resolve_adapter

        adapter = resolve_adapter(adapter_repo, adapter_revision)
        merged_root = root.parent / 'shared_models' / identity(
            dict(base=artifacts['model_identity'], adapter=adapter['hashes'], commit=adapter['revision'])
        )
        merged = prepare_model(artifacts['model_dir'], adapter_repo, adapter_revision, merged_root, adapter_input=adapter['path'])
        merged_dir = merged['native_dir']
        model_meta = dict(base=artifacts['model_identity'], adapter=merged['identity'])

    raw_rows = prepare_test_inputs(artifacts, cache_receipt)
    tokenizer = AutoTokenizer.from_pretrained(artifacts['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
    rows = _enrich_priortr_positions(raw_rows, tokenizer)

    encoded = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n' for r in rows).encode('utf-8')
    inputs_sha256 = hashlib.sha256(encoded).hexdigest()

    measurement = dict(
        schema='internvl-priortr-scores-v1',
        metrics=list(METRICS),
        dtype='float16',
        eps=PRIORTR_EPS,
        prior_anchor='img_end+1_newline',
        posterior_query='img_end_to_end_mean',
        head_aggregation='mean',
        layers=LAYERS,
        visual_tokens=VISUAL_TOKENS,
        batch_size=batch_size,
        model=model_meta,
        cache=cache_identity(cache_receipt),
        prepared=artifacts['test_sha256'],
        inputs_sha256=inputs_sha256,
        sources=_sources(),
        versions=_versions(),
    )
    fingerprint = identity(measurement)
    config = dict(
        output=str(root),
        count=len(rows),
        layers=LAYERS,
        visual_tokens=VISUAL_TOKENS,
        shards=2,
        batch_size=batch_size,
        query_chunk_size=query_chunk_size,
        eps=PRIORTR_EPS,
        base_dir=artifacts['model_dir'],
        merged_dir=merged_dir,
        cache_receipt=cache_receipt,
        inputs_file=str(root / 'inputs.jsonl'),
        inputs_sha256=inputs_sha256,
        measurement=measurement,
        fingerprint=fingerprint,
        source_provenance=source_identity or {},
        prepared_at=time.time(),
    )

    root.mkdir(parents=True, exist_ok=True)
    run_path = root / 'run.json'
    inputs_path = root / 'inputs.jsonl'
    with FileLock(str(root / 'prepare.lock')):
        if run_path.exists():
            if resolved == 'measure':
                raise FileExistsError('Run already exists; use RUN_MODE="resume" or "auto", or choose a new OUTPUT.')
            old = read_json(run_path)
            if old['fingerprint'] != fingerprint:
                raise ValueError('Resume measurement identity mismatch; choose a new OUTPUT directory.')
            return run_path
        if resolved == 'resume':
            raise FileNotFoundError('No existing run.json to resume.')
        atomic_jsonl(inputs_path, rows)
        atomic_json(run_path, config)
    return run_path


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().split(') ', 1)[1].startswith('Z'):
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def launch_workers(run_config_path) -> list:
    config = read_json(run_config_path)
    root = Path(config['output'])
    if (root / 'complete.json').exists():
        return []
    with FileLock(str(root / 'launch.lock')):
        records = [read_json(root / f'worker{r}.json') if (root / f'worker{r}.json').exists() else {} for r in range(2)]
        live = [_pid_alive(r.get('pid')) for r in records]
        if all(live):
            if any(r.get('fingerprint') != config['fingerprint'] for r in records):
                raise ValueError('Live worker fingerprint mismatch')
            return records
        if any(live):
            raise RuntimeError('One GPU worker is still running; wait or stop it before relaunching both.')
        (root / 'go.json').unlink(missing_ok=True)
        for r in range(2):
            (root / f'status{r}.json').unlink(missing_ok=True)

        source_root = str(Path(__file__).resolve().parent.parent)
        launched = []
        try:
            for rank in range(2):
                log = root / f'worker{rank}.log'
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
                with log.open('ab') as stream:
                    proc = subprocess.Popen(
                        [sys.executable, '-m', 'internvl_priortr_scores.worker', '--config', str(Path(run_config_path).resolve()), '--rank', str(rank)],
                        cwd=source_root,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                _PROCESSES[proc.pid] = proc
                rec = dict(pid=proc.pid, rank=rank, fingerprint=config['fingerprint'], log=str(log), launched_at=time.time())
                atomic_json(root / f'worker{rank}.json', rec)
                launched.append(rec)
        except BaseException:
            for rec in launched:
                p = _PROCESSES.get(rec['pid'])
                if p is not None and p.poll() is None:
                    p.terminate()
            raise
        return launched


def wait_workers(run_config_path, poll_interval: float = 1.0):
    from tqdm.auto import tqdm

    config = read_json(run_config_path)
    root = Path(config['output'])
    if (root / 'complete.json').exists():
        return
    totals = [math.ceil(len(shard_indices(config['count'], r, 2)) / config['batch_size']) for r in range(2)]
    bars = []
    try:
        bars = [tqdm(total=n, desc=f'GPU {r}', unit='batch', position=r) for r, n in enumerate(totals)]
        total_bar = tqdm(total=sum(totals), desc='All PriorTR batches', unit='batch', position=2)
        bars.append(total_bar)
        while True:
            states = [read_json(root / f'status{r}.json') if (root / f'status{r}.json').exists() else {} for r in range(2)]
            for rank, st in enumerate(states):
                if st.get('state') == 'failed':
                    raise RuntimeError(f"GPU {rank} failed: {st.get('error')}; log: {root / f'worker{rank}.log'}")
                pidfile = root / f'worker{rank}.json'
                if st.get('state') != 'done' and pidfile.exists():
                    rec = read_json(pidfile)
                    if time.time() - rec['launched_at'] > 15 and not _pid_alive(rec['pid']):
                        raise RuntimeError(f"GPU {rank} exited unexpectedly; check log {rec['log']}")
                if st and st.get('state') not in ('done', 'failed') and time.time() - st.get('heartbeat', time.time()) > 180:
                    raise RuntimeError(f"GPU {rank} heartbeat stale; check log {root / f'worker{rank}.log'}")
                work = int(st.get('work', 0))
                bars[rank].update(max(0, work - bars[rank].n))
                bars[rank].set_postfix(stage=st.get('stage', 'starting'), samples=st.get('processed', 0))
            total_bar.update(max(0, sum(b.n for b in bars[:2]) - total_bar.n))
            if all(s.get('state') in ('ready', 'running', 'done') for s in states) and not (root / 'go.json').exists():
                atomic_json(root / 'go.json', dict(fingerprint=config['fingerprint']))
            if all(s.get('state') == 'done' for s in states):
                return
            time.sleep(poll_interval)
    finally:
        for b in bars:
            b.close()


def finalize_results(run_config_path) -> dict:
    config = read_json(run_config_path)
    rows = read_jsonl(config['inputs_file'])
    metadata = dict(measurement=config['measurement'], source_provenance=config.get('source_provenance', {}))
    return finalize_priortr_exports(config, rows, metadata)
