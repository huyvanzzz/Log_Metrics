"""Controller: validate once, persist relocatable state, schedule sequential configs."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from filelock import FileLock
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from .config import (
    COUNT,
    DEFAULT_LAYERS,
    DEFAULT_RELEVANCE_SIGN,
    GENERATION,
    assignments,
    config_name,
    validate_options,
)
from .state import BatchStore, initialize, read_run

_PROCESSES = {}


def execution_identity():
    root = Path(__file__).resolve().parents[1]
    files = [
        f'internvl_cdpruner/{n}.py'
        for n in ('config', 'cdpruner', 'data', 'generation', 'state', 'worker', 'preflight', 'runtime')
    ]
    files += ['internvl_benchmark/adapter.py', 'internvl_analysis/parity.py']
    return dict(
        sources={n: digest(root / n) for n in files},
        versions={
            n: importlib.metadata.version(n)
            for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')
        },
    )


def assert_execution(run):
    if run['experiment']['execution'] != execution_identity():
        raise ValueError('Inference code/library identity changed; choose a new OUTPUT')


def pid_alive(pid):
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def ensure_idle(root):
    root = Path(root)
    for path in root.glob('worker[01].json'):
        if pid_alive(read_json(path)['pid']):
            raise RuntimeError('Worker still running; reconnect with wait_workers, do not change schedule')
    from scripts.kaggle_source_setup import ensure_no_workers

    ensure_no_workers([root])


def _complete(root, run, layer):
    folder = Path(root) / 'configs' / config_name(layer, run['experiment']['k'])
    if not (folder / 'complete.json').exists():
        return False
    store = BatchStore(root, run, layer)
    meta = read_json(folder / 'complete.json')
    if meta['fingerprint'] != store.fingerprint or digest(folder / 'predictions.jsonl') != meta['predictions_sha256']:
        raise ValueError('Complete config checksum mismatch')
    store.finalized_rows()
    return True


def resolve_mode(output, mode, layers, k, batch_size, relevance_sign=DEFAULT_RELEVANCE_SIGN):
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root = Path(output)
    if mode == 'report':
        run = read_run(root)
        chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
        validate_options(
            chosen,
            run['experiment']['k'],
            run['experiment']['batch_size'],
            run['experiment'].get('relevance_sign', DEFAULT_RELEVANCE_SIGN),
        )
        if not all(_complete(root, run, l) for l in chosen):
            raise ValueError('Report requires completed requested configs')
        return 'report'
    layers, k, batch_size, relevance_sign = validate_options(layers, k, batch_size, relevance_sign)
    if not (root / 'run.json').exists():
        if mode == 'resume':
            raise FileNotFoundError('No run to resume')
        return 'measure'
    run = read_run(root)
    if mode == 'measure':
        raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
    if (
        run['experiment']['k'] != k
        or run['experiment']['batch_size'] != batch_size
        or run['experiment'].get('relevance_sign', 1) != relevance_sign
    ):
        raise ValueError('K/batch/relevance_sign changed; choose a new OUTPUT')
    return 'report' if all(_complete(root, run, l) for l in layers) else 'resume'


def _resolve_model_and_prepared(root, merged_input, adapter_repo, adapter_revision, base_input, prepared_input):
    from internvl_analysis.checkpoint import MODEL_ID, REVISION, prepare_model, verify_artifact
    from internvl_benchmark.artifacts import PREPARED_ID, PREPARED_REVISION, PREPARED_SHA256, resolve_artifacts

    artifact = None
    if merged_input:
        artifact = verify_artifact(merged_input)
    else:
        roots = [
            Path('/kaggle/working/internvl_analysis_outputs/shared_models'),
            Path('/kaggle/input'),
            root / 'shared_models',
        ]
        for search in roots:
            if not search.exists():
                continue
            for path in sorted(search.rglob('manifest.json')):
                try:
                    meta = read_json(path)
                except (OSError, ValueError):
                    continue
                if meta.get('schema') != 'internvl-analysis-merged-v1' or meta.get('status') != 'complete':
                    continue
                ident = meta.get('identity', {})
                base = ident.get('base', {})
                if base.get('model_id') != MODEL_ID or base.get('revision') != REVISION:
                    continue
                if adapter_repo and ident.get('adapter', {}).get('repo') != adapter_repo:
                    continue
                try:
                    artifact = verify_artifact(path.parent)
                    break
                except (ValueError, KeyError):
                    continue
            if artifact is not None:
                break

    if artifact is None:
        if not adapter_repo:
            raise ValueError('Provide MERGED_MODEL_INPUT or ADAPTER_REPO to resolve the fine-tuned InternVL model')
        raw = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=prepared_input)
        key = identity(
            dict(
                base=raw['model_identity'],
                adapter_repo=adapter_repo,
                adapter_revision=adapter_revision,
                merge_code=digest(Path(__file__).parent.parent / 'internvl_analysis' / 'checkpoint.py'),
            )
        )
        artifact = prepare_model(raw['model_dir'], adapter_repo, adapter_revision, root / 'shared_models' / key)

    if prepared_input:
        prepared = Path(prepared_input)
        if prepared.is_dir():
            matches = list(prepared.rglob('test.jsonl'))
            if len(matches) != 1:
                raise ValueError('Set PREPARED_INPUT to one test.jsonl')
            prepared = matches[0]
    else:
        from huggingface_hub import hf_hub_download

        prepared = Path(
            hf_hub_download(PREPARED_ID, 'test.jsonl', repo_type='dataset', revision=PREPARED_REVISION)
        )
    if digest(prepared) != PREPARED_SHA256:
        raise ValueError('Prepared data identity differs')

    return artifact, dict(
        model_dir=artifact['path'],
        prepared_file=str(prepared.resolve()),
        model_identity=artifact['identity']['base'],
        test_sha256=digest(prepared),
    )


def prepare_run(
    output,
    *,
    layer_ids=DEFAULT_LAYERS,
    top_k=64,
    batch_size=8,
    relevance_sign=DEFAULT_RELEVANCE_SIGN,
    projected_cache_input='',
    merged_model_input='',
    adapter_repo='',
    adapter_revision='main',
    base_input='',
    prepared_input='',
    mode='auto',
    source_identity=None,
):
    layers, k, batch, relevance_sign = validate_options(layer_ids, top_k, batch_size, relevance_sign)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, layers, k, batch, relevance_sign)
    if resolved == 'report':
        ensure_idle(root)
        atomic_json(root / 'requested.json', dict(layers=layers, mode='report'))
        return root / 'run.json'
    ensure_idle(root)
    if (root / 'run.json').exists():
        assert_execution(read_run(root))

    root.mkdir(parents=True, exist_ok=True)
    artifact, artifacts = _resolve_model_and_prepared(
        root, merged_model_input, adapter_repo, adapter_revision, base_input, prepared_input
    )
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import cache_identity, validate_analysis_cache

    cache = validate_analysis_cache(
        find_cache(projected_cache_input), model_identity=artifact['identity']['base']
    )
    from internvl_analysis.inputs import prepare_test_inputs

    rows = prepare_test_inputs(artifacts, cache)
    from internvl_benchmark.scoring import metric_preflight

    scoring = metric_preflight()
    exp = dict(
        count=COUNT,
        k=k,
        batch_size=batch,
        relevance_sign=relevance_sign,
        generation=GENERATION,
        model=artifact['identity'],
        merged_files=artifact['files'],
        cache=cache_identity(cache),
        prepared=artifacts['test_sha256'],
        mapping=identity(rows),
        execution=execution_identity(),
        selection='cdpruner_conditional_diversity_dpp_v1',
        prune='before_block0_original_rope',
    )
    run = initialize(root, exp, rows, layers, resolved)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(root / 'requested.json', dict(layers=layers, mode=resolved))
    atomic_json(
        root / 'provenance.json',
        dict(source=source_identity or {}, model_dir=artifact['path'], scoring_preflight=scoring),
    )
    return root / 'run.json'


def launch_workers(path):
    root = Path(path).resolve().parent
    run = read_run(root)
    layers = read_json(root / 'requested.json')['layers']
    assert_execution(run)
    with FileLock(str(root / 'launch.lock'), timeout=0):
        active = root / 'active.json'
        if active.exists():
            old = read_json(active)
            records = [
                read_json(root / f'worker{r}.json')
                for r in range(len(old['assignments']))
                if (root / f'worker{r}.json').exists()
            ]
            live = [r for r in records if r.get('attempt') == old['id'] and pid_alive(r['pid'])]
            if live:
                if old['layers'] != layers:
                    raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending = [l for l in layers if not _complete(root, run, l)]
        if not pending:
            return dict(id=None, assignments=[], layers=layers)
        if not (root / 'execution.json').exists():
            raise ValueError('Prepare artifacts before launch')
        schedule = dict(
            id=uuid.uuid4().hex,
            created_at=time.time(),
            layers=layers,
            assignments=assignments(pending),
            fingerprint=run['fingerprint'],
        )
        attempt = root / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / 'internvl-cdpruner-processes'
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        try:
            for rank in range(len(schedule['assignments'])):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                source = Path(__file__).resolve().parents[1]
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(
                    root / f'status{rank}.json',
                    dict(
                        rank=rank,
                        attempt=schedule['id'],
                        state='launched',
                        heartbeat=time.time(),
                        processed=0,
                        completed_layers=[],
                    ),
                )
                with log.open('ab') as stream:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            '-m',
                            'internvl_cdpruner.worker',
                            '--output',
                            str(root),
                            '--rank',
                            str(rank),
                            '--attempt',
                            schedule['id'],
                        ],
                        cwd=str(source),
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                _PROCESSES[p.pid] = p
                launched.append(p)
                record = dict(pid=p.pid, rank=rank, attempt=schedule['id'], log=str(log), output=str(root))
                atomic_json(root / f'worker{rank}.json', record)
                atomic_json(registry / f'worker-{p.pid}.json', record)
        except BaseException:
            for p in launched:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            raise
        return schedule


def wait_workers(path, poll_interval=1):
    from tqdm.auto import tqdm

    root = Path(path).resolve().parent
    run = read_run(root)
    if not (root / 'active.json').exists():
        return
    schedule = read_json(root / 'active.json')
    n = len(schedule['assignments'])
    if n == 0:
        return
    count = run['experiment']['count']
    bars = [tqdm(total=count * len(ls), desc=f'GPU {r}', unit='question', position=r) for r, ls in enumerate(schedule['assignments'])]
    total = tqdm(total=count * sum(map(len, schedule['assignments'])), desc='Total committed', unit='question', position=n)
    done_at = None
    try:
        while True:
            states = [read_json(root / f'status{r}.json') for r in range(n)]
            done = 0
            for rank, state in enumerate(states):
                if state.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; reconnect after launch completes')
                record = read_json(root / f'worker{rank}.json')
                if state.get('state') == 'failed':
                    raise RuntimeError(f'GPU {rank}: {state.get("error")}; log: {record["log"]}')
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    raise RuntimeError(f'GPU {rank} exited; see {record["log"]}')
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > 180:
                    raise RuntimeError(f'GPU {rank} heartbeat stale; see {record["log"]}')
                completed = state.get('completed_layers', [])
                stage = state.get('stage')
                current = state.get('processed', 0) if (stage == 'generation' and state.get('layer') not in completed) else 0
                value = len(completed) * count + current
                done += value
                bars[rank].update(max(0, value - bars[rank].n))
                bars[rank].set_postfix(
                    stage=stage,
                    layer=state.get('layer'),
                    K=run['experiment']['k'],
                    batch=run['experiment']['batch_size'],
                    batch_age=round(time.time() - state['batch_start']) if state.get('batch_start') else None,
                )
            total.update(max(0, done - total.n))
            if (
                all(s.get('state') in ('ready', 'running', 'done') for s in states)
                and not (root / 'attempts' / schedule['id'] / 'go.json').exists()
            ):
                atomic_json(root / 'attempts' / schedule['id'] / 'go.json', dict(fingerprint=run['fingerprint']))
            if all(s.get('state') == 'done' for s in states):
                if all(not pid_alive(read_json(root / f'worker{r}.json')['pid']) for r in range(n)):
                    return
                if done_at is None:
                    done_at = time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Workers published done but have not exited; inspect logs before reporting')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(
            root / 'attempts' / schedule['id'] / 'abort.json',
            dict(error=f'{type(exc).__name__}: {exc}', fingerprint=run['fingerprint']),
        )
        raise
    finally:
        for bar in bars:
            bar.close()
        total.close()
