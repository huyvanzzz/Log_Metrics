"""Controller for 2-GPU MVPruner Layer-16 benchmark (200->60 & 100->28) scored by drivevqa_eval."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .config import (
    ADAPTER_REPO,
    ADAPTER_REVISION,
    BENCH_BATCH_SIZE,
    CONFIG_NAMES,
    SCHEMA,
    average_visual_tokens,
    method_config,
    validate_configs,
)

_PROCESSES: dict[int, subprocess.Popen] = {}


def _split_batch_starts(count: int, batch_size: int, num_gpus: int = 2) -> list[list[int]]:
    starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [starts]
    n = len(starts)
    return [starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def _config_complete(root: Path, cname: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / cname / 'batches'
    for s in range(0, count, batch_size):
        if (
            not (batches_dir / f'batch_{s:06d}.jsonl').exists()
            or not (batches_dir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def _spawn_workers(root: Path, assignments: list[tuple[int, str, int]]) -> None:
    from tqdm.auto import tqdm

    attempt = uuid.uuid4().hex[:8]
    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cname, r_total in assignments:
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(rank),
            PYTHONUNBUFFERED='1',
            USE_TF='0',
            USE_FLAX='0',
            USE_TORCH='1',
        )
        env['PYTHONPATH'] = os.pathsep.join(
            [source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        )
        log_path = root / f'worker_rank{rank}_{cname}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'internvl_mvpruner_l16.worker',
                '--root',
                str(root),
                '--rank',
                str(rank),
                '--config',
                cname,
                '--attempt',
                attempt,
            ],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path, cname, int(r_total))
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_units = sum(int(r_total) for _, _, r_total in assignments)
        for pos, (rank, cname, r_total) in enumerate(assignments):
            bars[rank] = tqdm(total=max(1, int(r_total)), desc=f'GPU {rank} ({cname})', unit='sample', position=pos)
            bars[rank].set_postfix(stage='loading_model')
        if len(assignments) > 1:
            total_bar = tqdm(total=max(1, total_units), desc='Total', unit='sample', position=len(assignments))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cname, r_total) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker {cname} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}'
                    )
                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, r_total)
                total_done += done_r
                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                bars[rank].set_postfix(stage=st.get('stage', state_val))
                if rc is None or state_val != 'done':
                    all_done = False

            if total_bar is not None:
                delta_total = total_done - total_bar.n
                if delta_total > 0:
                    total_bar.update(delta_total)

            if not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(go_file, dict(attempt=attempt, started=time.time()))
                go_sent = True

            if all_done:
                if total_bar is not None and total_bar.n < total_units:
                    total_bar.update(total_units - total_bar.n)
                break
            time.sleep(1.0)
    finally:
        for bar in bars.values():
            bar.close()
        if total_bar is not None:
            total_bar.close()
        for rank, (proc, handle, _lp, _cn, _rt) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def prepare_mvpruner_l16_run(
    output,
    *,
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    configs=CONFIG_NAMES,
    batch_size: int = BENCH_BATCH_SIZE,
    run_preflight: bool = True,
) -> dict:
    """Resolve merged LoRA model, projected cache, and 16,817 test rows with exact question_positions."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    valid_configs = validate_configs(list(configs))

    if (
        (root / 'run.json').exists()
        and (root / 'execution.json').exists()
        and (root / 'test_inputs.jsonl').exists()
    ):
        run = read_json(root / 'run.json')
        if (
            run.get('schema') == SCHEMA
            and int(run.get('batch_size', -1)) == int(batch_size)
        ):
            if run.get('configs') != valid_configs:
                run['configs'] = valid_configs
                atomic_json(root / 'run.json', run)
            return dict(
                test_count=int(run['test_count']),
                configs=[
                    dict(name=c, avg_visual_tokens=round(average_visual_tokens(c), 2), stages=method_config(c)['stages'])
                    for c in valid_configs
                ],
                reused=True,
            )

    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    os.environ['USE_TORCH'] = '1'

    from internvl_online_pruning.artifacts import resolve_inputs

    test_rows, source, execution = resolve_inputs(
        root,
        adapter_repo='' if merged_model_input else ADAPTER_REPO,
        adapter_revision='' if merged_model_input else ADAPTER_REVISION,
        merged_model_input=merged_model_input,
        projected_cache_input=projected_cache_input,
        base_input=base_input,
        prepared_input=prepared_input,
    )

    atomic_jsonl(root / 'test_inputs.jsonl', test_rows)
    atomic_json(root / 'execution.json', execution)
    atomic_json(
        root / 'run.json',
        dict(
            schema=SCHEMA,
            source=source,
            configs=valid_configs,
            test_count=len(test_rows),
            batch_size=int(batch_size),
            run_preflight=bool(run_preflight),
        ),
    )
    return dict(
        test_count=len(test_rows),
        configs=[
            dict(name=c, avg_visual_tokens=round(average_visual_tokens(c), 2), stages=method_config(c)['stages'])
            for c in valid_configs
        ],
        reused=False,
    )


def build_report(output, *, score_fn=None) -> dict:
    """Score predictions strictly via drivevqa_eval.score.score_rows and bundle mvpruner_l16_results.zip."""
    if score_fn is None:
        from drivevqa_eval.score import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    summary_rows = []
    full_scores = {}
    for cname in run['configs']:
        m = method_config(cname)
        cdir = root / 'configs' / cname
        batches_dir = cdir / 'batches'
        preds = []
        elapsed_s = 0.0
        for s in range(0, count, batch_size):
            preds.extend(read_jsonl(batches_dir / f'batch_{s:06d}.jsonl'))
            elapsed_s += float(read_json(batches_dir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0))
        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

        atomic_jsonl(cdir / 'predictions.jsonl', preds)
        scored = score_fn(preds, count)
        full_scores[cname] = scored
        metrics = scored['metrics']
        display = scored.get('metrics_display', {})
        acc = scored['acc']
        raw_cider = float(metrics['CIDEr'])
        disp_cider = float(display['CIDEr']) if 'CIDEr' in display else raw_cider / 10.0

        summary_rows.append(
            dict(
                config=cname,
                stage1_keep=m['stages'][0]['keep'],
                stage2_before=m['stages'][1]['before'],
                stage2_keep=m['stages'][1]['keep'],
                attention_layer=m['attention_layer'],
                avg_visual_tokens=round(average_visual_tokens(m), 2),
                count=count,
                elapsed_s=round(elapsed_s, 2),
                acc_overall=round(float(acc['overall']['acc']), 6),
                acc_yes_no=round(float(acc['yes_no']['acc']), 6),
                acc_labels=round(float(acc['labels']['acc']), 6),
                **{mk: round(float(mv), 6) for mk, mv in metrics.items()},
                display_CIDEr=round(disp_cider, 6),
            )
        )

    report = dict(
        schema=run['schema'],
        test_count=count,
        configs=run['configs'],
        results=summary_rows,
        detailed_scores=full_scores,
    )
    report_json = root / 'report.json'
    atomic_json(report_json, report)

    summary_csv = root / 'summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / 'mvpruner_l16_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'summary.csv', 'report.json'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(
        report=report,
        report_json=str(report_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_benchmark_and_score(output, *, num_gpus: int = 2) -> dict:
    """Run GPU 0 = mvpruner_l16_153 (200->60) & GPU 1 = mvpruner_l16_76 (100->28), then score via drivevqa_eval."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    pending = [c for c in run['configs'] if not _config_complete(root, c, count, batch_size)]
    if pending:
        sched_path = root / 'shard_schedule.json'
        if len(pending) == 1 and num_gpus >= 2:
            cname = pending[0]
            shards = _split_batch_starts(count, batch_size, num_gpus=2)
            atomic_json(sched_path, dict(config=cname, shards=shards))
            assignments = [
                (r, cname, sum(min(batch_size, count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
        else:
            sched_path.unlink(missing_ok=True)
            assignments = [(int(method_config(c)['gpu']), c, count) for c in pending]
        _spawn_workers(root, assignments)

    print('[report] Scoring with drivevqa_eval.score.score_rows & building ZIP...', flush=True)
    return build_report(root)
