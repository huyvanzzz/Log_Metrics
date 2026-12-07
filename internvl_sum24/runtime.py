"""CPU preparation and reconnectable persistent two-GPU orchestration."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, read_json, digest, identity
from internvl_topk_benchmark.runtime import pid_alive, _PROCESSES


def ensure_idle(root):
    root = Path(root)
    for path in root.glob('worker[01].json'):
        if pid_alive(read_json(path)['pid']): raise RuntimeError('Workers running; reconnect with wait_workers')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def numeric_complete(root, run):
    from .state import config_complete
    from .reporting import verify_numeric
    if verify_numeric(root, run): return True
    return all(probing_stage_complete(root, run, r) for r in (0, 1)) and all(config_complete(root, run, n) for n in ('top_k', 'base'))


def probing_stage_complete(root, run, rank):
    from .probing import probing_complete
    from .reporting import verify_probing
    if verify_probing(root, run): return True
    return probing_complete(root, run, rank)


def resolve_mode(output, mode='auto'):
    from .state import read_run
    if mode not in ('auto', 'measure', 'resume', 'report'): raise ValueError('Unknown RUN_MODE')
    root = Path(output)
    if not (root/'run.json').exists():
        if mode in ('resume', 'report'): raise FileNotFoundError('No run to resume/report')
        return 'measure'
    if mode == 'measure': raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
    run = read_run(root)
    complete = numeric_complete(root, run)
    if mode == 'report' and not complete: raise ValueError('Report requires all numeric stages complete')
    return 'report' if complete else 'resume'


def _save_selection(root, reader, k):
    from .data import topk_indices
    from tqdm.auto import tqdm
    folder = Path(root)/'benchmark'/'top_k'; folder.mkdir(parents=True, exist_ok=True)
    target = folder/'selection.npy'
    fd, temporary = tempfile.mkstemp(dir=folder, suffix='.npy'); os.close(fd)
    try:
        selection = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint16, shape=(len(reader.samples), k))
        for start in tqdm(range(0, len(selection), 256), desc='Stable Top-K selection', unit='block'):
            selection[start:start+256] = topk_indices(reader.array[start:start+256], k)
        selection.flush(); del selection
        with open(temporary, 'r+b') as stream: os.fsync(stream.fileno())
        if target.exists():
            if digest(target) != digest(temporary): raise ValueError('Selection changed; choose new OUTPUT')
        else: os.replace(temporary, target)
    finally: Path(temporary).unlink(missing_ok=True)
    return digest(target)


def prepare_run(output, *, top_k=64, causal_top_k=64, batch_size=8, projected_cache_input='', merged_model_input='',
                base_input='', prepared_input='', mode='auto', source_identity=None):
    from .state import read_run, publish_run, execution_identity
    from .data import SumReader
    from .config import validate_causal_k
    causal_top_k=validate_causal_k(causal_top_k)
    if type(top_k) is not int or not 1 <= top_k <= 1536: raise ValueError('TOP_K must be integer 1–1536')
    if type(batch_size) is not int or batch_size < 1: raise ValueError('BATCH_SIZE must be positive integer')
    root = Path(output).resolve(); resolved = resolve_mode(root, mode)
    ensure_idle(root)
    if (root/'run.json').exists():
        old = read_run(root, check_execution=resolved != 'report')
        if old['policy']['k'] != top_k or old['policy']['batch_size'] != batch_size or old['policy'].get('causal_top_k',32)!=causal_top_k:
            raise ValueError('K/batch changed; choose new OUTPUT')
        if resolved == 'report': return root/'run.json'
    reader = SumReader(root/'prompt')
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache, cache_identity
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_topk_benchmark.data import align_rows
    from internvl_analysis.inputs import prepare_test_inputs, filtered_data
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']: raise ValueError('Cache differs from prompt producer')
    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    rows = prepare_test_inputs(artifacts, cache); align_rows(rows, reader.samples)
    probes, filtered = filtered_data(Path(__file__).resolve().parents[1]/'data'/'drivelm_attention_v1', rows)
    from internvl_benchmark.scoring import metric_preflight
    scoring = metric_preflight()
    selection_sha = _save_selection(root, reader, top_k)
    execution = execution_identity()
    policy = dict(k=top_k, causal_top_k=causal_top_k, batch_size=batch_size, test_count=len(rows), probing_count=len(probes))
    from internvl_topk_benchmark.config import GENERATION
    shared = dict(source=measurement, execution=execution, batch_size=batch_size)
    identities = dict(prompt=reader.manifest['fingerprint'],
        probing=identity(dict(shared, policy='sum24-natural64-allkeep-flexk-v2', causal_top_k=causal_top_k, mapping=identity(probes), filtered=filtered)),
        top_k=identity(dict(shared, generation=GENERATION, prompt=reader.manifest['fingerprint'], k=top_k, selection=selection_sha, mapping=identity(rows))),
        base=identity(dict(shared, generation=GENERATION, mapping=identity(rows))))
    run = dict(schema='internvl-sum24-workflow-v1', policy=policy, identities=identities, source=measurement,
               files={'benchmark/top_k/selection.npy': selection_sha}, execution=execution)
    publish_run(root, run, rows, probes)
    atomic_json(root/'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(root/'provenance.json', dict(source=source_identity or {}, model_dir=artifact['path'], filtered=filtered, scoring_preflight=scoring))
    return root/'run.json'


def launch_workers(path):
    from .state import read_run, config_complete
    root = Path(path).resolve(); root = root.parent if root.name == 'run.json' else root
    run = read_run(root, check_execution=True)
    with FileLock(str(root/'launch.lock'), timeout=0):
        active = root/'active.json'
        if active.exists():
            old = read_json(active)
            live = [read_json(root/f'worker{r}.json') for r in old.get('participants', (0, 1)) if (root/f'worker{r}.json').exists()]
            live = [record for record in live if record.get('attempt') == old['id'] and pid_alive(record['pid'])]
            if live:
                if old['fingerprint'] != run['fingerprint']: raise RuntimeError('Live schedule identity differs')
                return old
        ensure_idle(root)
        if numeric_complete(root, run): return dict(id=None, assignments=[])
        if not (root/'execution.json').exists(): raise ValueError('Prepare execution artifacts before launch')
        probing = [rank for rank in (0, 1) if not probing_stage_complete(root, run, rank)]
        benchmark = [rank for rank, name in enumerate(('top_k', 'base')) if not config_complete(root, run, name)]
        participants = sorted(set(probing+benchmark))
        schedule = dict(id=uuid.uuid4().hex, created_at=time.time(), assignments=['top_k', 'base'],
                        participants=participants, probing_participants=probing, benchmark_participants=benchmark, fingerprint=run['fingerprint'])
        attempt = root/'attempts'/schedule['id']; atomic_json(attempt/'schedule.json', schedule); atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir())/'internvl-sum24-processes'; registry.mkdir(parents=True, exist_ok=True)
        launched = []
        try:
            for rank in participants:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                source = Path(__file__).resolve().parents[1]
                env['PYTHONPATH'] = str(source)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt/f'worker{rank}.log'
                atomic_json(root/f'status{rank}.json', dict(rank=rank, attempt=schedule['id'], state='launched', heartbeat=time.time(), processed=0))
                options = dict(cwd=str(source), env=env, stderr=subprocess.STDOUT)
                if os.name == 'nt': options['creationflags'] = subprocess.CREATE_NO_WINDOW
                with log.open('ab') as stream:
                    process = subprocess.Popen([sys.executable, '-m', 'internvl_sum24.worker', '--output', str(root), '--rank', str(rank), '--attempt', schedule['id']], stdout=stream, **options)
                _PROCESSES[process.pid] = process; launched.append(process)
                record = dict(pid=process.pid, rank=rank, attempt=schedule['id'], log=str(log), output=str(root))
                atomic_json(root/f'worker{rank}.json', record); atomic_json(registry/f'worker-{process.pid}.json', record)
        except BaseException:
            for process in launched:
                if process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill(); process.wait()
            raise
        return schedule


def wait_workers(path, poll_interval=1):
    from .state import read_run
    from tqdm.auto import tqdm
    root = Path(path).resolve(); root = root.parent if root.name == 'run.json' else root
    run = read_run(root)
    if not (root/'active.json').exists(): return
    schedule = read_json(root/'active.json'); done_at = None
    if schedule['fingerprint'] != run['fingerprint']: raise RuntimeError('Schedule identity differs')
    policy = run.get('policy', {})
    probe_count, test_count = policy.get('probing_count', 0), policy.get('test_count', 0)
    participants = schedule.get('participants', [0, 1])
    sizes = {rank: (((probe_count+1)//2 if rank == 0 else probe_count//2) if rank in schedule.get('probing_participants', [0, 1]) else 0)
            +(test_count if rank in schedule.get('benchmark_participants', [0, 1]) else 0) for rank in participants}
    bars = {rank: tqdm(total=sizes[rank], desc=f'GPU {rank}', unit='question', position=position) for position, rank in enumerate(participants)}
    total = tqdm(total=sum(sizes.values()), desc='Total committed', unit='question', position=len(participants))
    try:
        while True:
            states = [read_json(root/f'status{rank}.json') for rank in participants]
            for rank, state in zip(participants, states):
                record = read_json(root/f'worker{rank}.json')
                if state.get('attempt') != schedule['id'] or record.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; reconnect after launch completes')
                if state['state'] == 'failed': raise RuntimeError(f'GPU {rank}: {state.get("error")}; log: {record["log"]}')
                if state['state'] != 'done' and not pid_alive(record['pid']): raise RuntimeError(f'GPU {rank} exited; log: {record["log"]}')
                if state['state'] != 'done' and time.time()-state.get('heartbeat', 0) > 180: raise RuntimeError(f'GPU {rank} heartbeat stale; log: {record["log"]}')
                value = sizes[rank] if state['state'] == 'done' else (state.get('probing_processed', 0) if rank in schedule.get('probing_participants', [0, 1]) else 0)+(state.get('benchmark_processed', 0) if rank in schedule.get('benchmark_participants', [0, 1]) else 0)
                bars[rank].update(max(0, value-bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage'), batch=policy.get('batch_size'), K=policy.get('k'),
                    config=state.get('config'), condition=state.get('condition'), work=state.get('work'),
                    detail=state.get('detail'), log=record['log'],
                    batch_age=round(time.time()-state['batch_start']) if state.get('batch_start') else None)
            total.update(max(0, sum(bar.n for bar in bars.values())-total.n))
            if all(state['state'] == 'done' for state in states):
                if not numeric_complete(root, run): raise RuntimeError('Done status has incomplete numeric receipts')
                if all(not pid_alive(read_json(root/f'worker{rank}.json')['pid']) for rank in participants): return
                if done_at is None: done_at = time.time()
                if time.time()-done_at > 30: raise RuntimeError('Workers published done but did not exit')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(root/'attempts'/schedule['id']/'abort.json', dict(error=f'{type(exc).__name__}: {exc}', fingerprint=run['fingerprint']))
        raise
    finally:
        for bar in bars.values(): bar.close()
        total.close()
