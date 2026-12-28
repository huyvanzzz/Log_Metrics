"""End-to-end controller for full online MAP (arXiv:2608.06411v2) on 2x T4 GPUs."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .config import (
    ADAPTER_REPO,
    ADAPTER_REVISION,
    BENCH_BATCH_SIZE,
    EVAL_SPECS,
    EXTRACT_BATCH_SIZE,
    EXTRACT_CHUNK_SIZE,
    LAYERS,
    PREDICTOR_CFG,
    REFERENCE_QUESTION,
    SCHEMA,
    SPLIT_CFG,
    TRAIN_CFG,
    VISUAL,
    validate_eval_specs,
)
from .data import (
    build_ref_rows,
    load_router_train_records,
    make_stratified_frame_split,
    pack_question_arrays,
    tokenize_with_question_positions,
)
from .e1_split import make_e1_nested_split
from .extract import _atomic_npy, compute_qcts_from_24layer, finalize_24layer_array

_PROCESSES: dict[int, subprocess.Popen] = {}


def _split_chunks(count: int, chunk_size: int, num_gpus: int = 2) -> list[list[int]]:
    starts = list(range(0, int(count), int(chunk_size)))
    if num_gpus <= 1:
        return [starts]
    n = len(starts)
    return [starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if (
            not (batches_dir / f'batch_{s:06d}.jsonl').exists()
            or not (batches_dir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def _resolve_router_nll(router_nll_input: str = '') -> Path:
    if router_nll_input:
        p = Path(router_nll_input).resolve()
        if not p.is_file():
            raise FileNotFoundError(f'router_nll_input not found: {p}')
        return p
    default = Path(__file__).resolve().parents[1] / 'router' / 'router_nll.json'
    if default.is_file():
        return default
    raise FileNotFoundError('Could not locate router/router_nll.json; pass router_nll_input explicitly')


def _spawn_workers(
    root: Path,
    phase: str,
    assignments: list[tuple[int, str, int]],
    *,
    use_go_barrier: bool = False,
) -> None:
    """Spawn 1 or 2 GPU subprocess workers with live tqdm monitoring."""
    from tqdm.auto import tqdm

    attempt = uuid.uuid4().hex[:8]
    go_file = root / 'go.json'
    if use_go_barrier:
        go_file.unlink(missing_ok=True)

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cname, r_total in assignments:
        sp = root / f'status_{phase}_rank{rank}.json'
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
        suffix = f'_{cname}' if cname else ''
        log_path = root / f'worker_{phase}_rank{rank}{suffix}.log'
        handle = log_path.open('a', encoding='utf-8')
        cmd = [
            sys.executable,
            '-m',
            'internvl_map_predictor.worker',
            '--root',
            str(root),
            '--phase',
            phase,
            '--rank',
            str(rank),
            '--attempt',
            attempt,
        ]
        if cname:
            cmd.extend(['--config', cname])
        proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        procs[rank] = (proc, handle, log_path, cname, int(r_total))
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_units = sum(int(r_total) for _, _, r_total in assignments)
        for pos, (rank, cname, r_total) in enumerate(assignments):
            label = f'GPU {rank} ({cname or phase})'
            bars[rank] = tqdm(total=max(1, int(r_total)), desc=label, position=pos)
            bars[rank].set_postfix(stage='starting')
        if len(assignments) > 1:
            total_bar = tqdm(total=max(1, total_units), desc=f'Total ({phase})', position=len(assignments))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cname, r_total) in procs.items():
                sp = root / f'status_{phase}_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker {phase} {cname} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}'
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

            if use_go_barrier and not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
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


def prepare_map_predictor_run(
    output,
    *,
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    router_nll_input: str = '',
    precomputed_attn_dir: str = '',
    train_split_mode: str = 'stratified_90_10',
    train_rate: int = 100,
    epochs: int = TRAIN_CFG['epochs'],
    batch_size: int = BENCH_BATCH_SIZE,
    extract_batch_size: int = EXTRACT_BATCH_SIZE,
    extract_chunk_size: int = EXTRACT_CHUNK_SIZE,
    eval_specs=EVAL_SPECS,
    run_preflight: bool = True,
) -> dict:
    """Resolve model/all-splits cache/test rows, build train/val split, pack predictor inputs."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs = validate_eval_specs(eval_specs)
    train_cfg = dict(TRAIN_CFG, epochs=int(epochs))
    if train_split_mode not in ('stratified_90_10', 'e1_nested'):
        raise ValueError(f'Unknown train_split_mode: {train_split_mode}')

    if (
        (root / 'run.json').exists()
        and (root / 'execution.json').exists()
        and (root / 'predictor_inputs.npz').exists()
        and (root / 'split_report.json').exists()
    ):
        run = read_json(root / 'run.json')
        if (
            run.get('schema') == SCHEMA
            and run.get('eval_specs') == specs
            and int(run.get('train_cfg', {}).get('epochs', -1)) == int(epochs)
            and int(run.get('batch_size', -1)) == int(batch_size)
            and run.get('train_split_mode', 'stratified_90_10') == str(train_split_mode)
            and int(run.get('train_rate', 100)) == int(train_rate)
        ):
            if precomputed_attn_dir and run.get('precomputed_attn_dir') != str(precomputed_attn_dir):
                run['precomputed_attn_dir'] = str(precomputed_attn_dir)
                atomic_json(root / 'run.json', run)
            return read_json(root / 'split_report.json')

    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    os.environ['USE_TORCH'] = '1'

    from internvl_online_pruning.artifacts import resolve_inputs
    from internvl_router.prepare import extract_embedding

    test_rows, source, execution = resolve_inputs(
        root,
        adapter_repo='' if merged_model_input else ADAPTER_REPO,
        adapter_revision='' if merged_model_input else ADAPTER_REVISION,
        merged_model_input=merged_model_input,
        projected_cache_input=projected_cache_input,
        base_input=base_input,
        prepared_input=prepared_input,
    )
    model_dir = execution['model_dir']
    cache_index = execution['cache_receipt']['index']

    router_nll_path = _resolve_router_nll(router_nll_input)
    train_records = load_router_train_records(router_nll_path, cache_index)
    if train_split_mode == 'e1_nested':
        split, split_report = make_e1_nested_split(
            train_records,
            rate=int(train_rate),
            seed=int(SPLIT_CFG['seed']),
        )
    else:
        split, split_report = make_stratified_frame_split(train_records, **SPLIT_CFG)

    train_rows = tokenize_with_question_positions(train_records, model_dir)
    unique_fidx = list(dict.fromkeys(int(r['feature_index']) for r in train_rows))
    fidx_to_slot = {fidx: slot for slot, fidx in enumerate(unique_fidx)}
    train_frame_slots = np.array([fidx_to_slot[int(r['feature_index'])] for r in train_rows], dtype=np.int64)
    ref_rows = build_ref_rows(unique_fidx, model_dir, REFERENCE_QUESTION)

    q_token_ids = set()
    for rows in (train_rows, test_rows):
        for r in rows:
            ids = r['input_ids']
            for p in r['question_positions']:
                q_token_ids.add(int(ids[int(p)]))
    vocab_ids = np.array(sorted(q_token_ids), dtype=np.int32)
    embedding, vocab, embedding_sha256 = extract_embedding(model_dir, vocab_ids)

    train_packed = pack_question_arrays(train_rows, vocab)
    test_packed = pack_question_arrays(test_rows, vocab)
    train_frame_indices = np.array([int(r['feature_index']) for r in train_rows], dtype=np.int64)
    test_frame_indices = np.array([int(r['feature_index']) for r in test_rows], dtype=np.int64)

    _atomic_npy(root / 'vocab.npy', vocab)
    _atomic_npy(root / 'embedding.npy', embedding)
    _atomic_npy(root / 'split.npy', split)
    np.savez(
        root / 'predictor_inputs.npz',
        train_offsets=train_packed['offsets'],
        train_local_ids=train_packed['local_ids'],
        train_q_positions=train_packed['q_positions'],
        train_image_positions=train_packed['image_positions'],
        train_frame_indices=train_frame_indices,
        train_frame_slots=train_frame_slots,
        test_offsets=test_packed['offsets'],
        test_local_ids=test_packed['local_ids'],
        test_q_positions=test_packed['q_positions'],
        test_image_positions=test_packed['image_positions'],
        test_frame_indices=test_frame_indices,
    )

    atomic_jsonl(root / 'train_inputs.jsonl', train_rows)
    atomic_jsonl(root / 'ref_inputs.jsonl', ref_rows)
    atomic_jsonl(root / 'test_inputs.jsonl', test_rows)
    atomic_json(root / 'execution.json', execution)
    atomic_json(root / 'split_report.json', split_report)
    atomic_json(
        root / 'run.json',
        dict(
            schema=SCHEMA,
            source=source,
            reference_question=REFERENCE_QUESTION,
            predictor_cfg=dict(PREDICTOR_CFG),
            split_cfg=dict(SPLIT_CFG),
            train_split_mode=str(train_split_mode),
            train_rate=int(train_rate),
            train_cfg=train_cfg,
            eval_specs=specs,
            train_count=len(train_rows),
            ref_count=len(ref_rows),
            test_count=len(test_rows),
            vocab_size=int(len(vocab)),
            batch_size=int(batch_size),
            extract_batch_size=int(extract_batch_size),
            extract_chunk_size=int(extract_chunk_size),
            precomputed_attn_dir=str(precomputed_attn_dir or ''),
            run_preflight=bool(run_preflight),
        ),
    )
    return split_report


def _validate_precomputed_attn(attn_dir: Path, train_count: int, ref_count: int) -> tuple[Path, Path]:
    ref_p = attn_dir / 'ref_mean_attn.npy'
    tr_p = attn_dir / 'train_mean_attn.npy'
    if not ref_p.is_file() or not tr_p.is_file():
        raise FileNotFoundError(f'PRECOMPUTED_ATTN_DIR missing ref_mean_attn.npy or train_mean_attn.npy: {attn_dir}')
    ref_mm = np.load(ref_p, mmap_mode='r')
    tr_mm = np.load(tr_p, mmap_mode='r')
    if ref_mm.shape != (ref_count, LAYERS, VISUAL):
        raise ValueError(f'ref_mean_attn.npy shape {ref_mm.shape} != {(ref_count, LAYERS, VISUAL)}')
    if tr_mm.shape != (train_count, LAYERS, VISUAL):
        raise ValueError(f'train_mean_attn.npy shape {tr_mm.shape} != {(train_count, LAYERS, VISUAL)}')
    return tr_p, ref_p


def run_extract_and_qcts(output, *, num_gpus: int = 2) -> dict:
    """Extract & save full 24-layer ref + train mean attention (or reuse PRECOMPUTED_ATTN_DIR), then run FP64 QCTS."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    train_count = int(run['train_count'])
    ref_count = int(run['ref_count'])
    chunk_size = int(run['extract_chunk_size'])

    pre_dir = run.get('precomputed_attn_dir', '')
    if pre_dir:
        train_attn_path, ref_attn_path = _validate_precomputed_attn(Path(pre_dir).resolve(), train_count, ref_count)
    else:
        attn_dir = root / 'attention_24layer'
        ref_attn_path = attn_dir / 'ref_mean_attn.npy'
        train_attn_path = attn_dir / 'train_mean_attn.npy'

        if not ref_attn_path.is_file():
            shards = _split_chunks(ref_count, chunk_size, num_gpus=num_gpus)
            atomic_json(root / 'ref_schedule.json', dict(shards=shards))
            assignments = [
                (r, '', sum(min(chunk_size, ref_count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
            _spawn_workers(root, 'extract_ref', assignments)
            finalize_24layer_array(attn_dir / 'ref_chunks', ref_count, chunk_size, ref_attn_path)

        if not train_attn_path.is_file():
            shards = _split_chunks(train_count, chunk_size, num_gpus=num_gpus)
            atomic_json(root / 'train_schedule.json', dict(shards=shards))
            assignments = [
                (r, '', sum(min(chunk_size, train_count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
            _spawn_workers(root, 'extract_train', assignments)
            finalize_24layer_array(attn_dir / 'train_chunks', train_count, chunk_size, train_attn_path)

    qcts_dir = root / 'qcts'
    if (qcts_dir / 'p_star.npy').is_file() and (qcts_dir / 'qcts_stats.json').is_file():
        return read_json(qcts_dir / 'qcts_stats.json')

    npz = np.load(root / 'predictor_inputs.npz')
    train_rows = read_jsonl(root / 'train_inputs.jsonl')
    return compute_qcts_from_24layer(
        train_attn_path,
        ref_attn_path,
        npz['train_frame_slots'],
        out_dir=qcts_dir,
        questions=[r.get('question', '') for r in train_rows],
    )


def run_train_and_select(output) -> dict:
    """Train AttentionPredictor on GPU 0 (10 epochs FP32), then predict test p_hat & run MAP Eq. 4 diversity."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    epochs = int(run['train_cfg']['epochs'])

    if not ((root / 'predictor' / 'best_predictor.pt').is_file() and (root / 'predictor' / 'train_history.json').is_file()):
        _spawn_workers(root, 'train', [(0, '', epochs)])

    selections_ready = (root / 'predictor' / 'test_pred_p_hat.npy').is_file() and all(
        (root / 'configs' / s['name'] / 'selection.npy').is_file() for s in run['eval_specs']
    )
    if not selections_ready:
        _spawn_workers(root, 'predict_and_select', [(0, '', int(run['test_count']))])

    return dict(
        train_history=read_json(root / 'predictor' / 'train_history.json'),
        selection_stats=read_json(root / 'configs' / 'selection_stats.json'),
    )


def build_report(output, *, score_fn=None) -> dict:
    """Score predictions strictly via drivevqa_eval.score.score_rows and bundle results ZIP (excluding raw 24-layer .npy)."""
    if score_fn is None:
        from drivevqa_eval.score import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    summary_rows = []
    full_scores = {}
    for spec in run['eval_specs']:
        cname = spec['name']
        k = int(spec['k'])
        k0 = int(spec['k0'])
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
        acc = scored['acc']
        summary_rows.append(
            dict(
                config=cname,
                k=k,
                k0=k0,
                count=count,
                elapsed_s=round(elapsed_s, 2),
                acc_overall=round(float(acc['overall']['acc']), 6),
                acc_yes_no=round(float(acc['yes_no']['acc']), 6),
                acc_labels=round(float(acc['labels']['acc']), 6),
                **{mk: round(float(mv), 6) for mk, mv in metrics.items()},
            )
        )

    report = dict(
        schema=run['schema'],
        test_count=count,
        split_report=read_json(root / 'split_report.json') if (root / 'split_report.json').exists() else {},
        qcts_stats=read_json(root / 'qcts' / 'qcts_stats.json') if (root / 'qcts' / 'qcts_stats.json').exists() else {},
        train_history=read_json(root / 'predictor' / 'train_history.json') if (root / 'predictor' / 'train_history.json').exists() else {},
        selection_stats=read_json(root / 'configs' / 'selection_stats.json') if (root / 'configs' / 'selection_stats.json').exists() else {},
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

    zip_path = root / 'map_predictor_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            'run.json',
            'split_report.json',
            'qcts/qcts_stats.json',
            'predictor/train_history.json',
            'predictor/best_predictor.pt',
            'configs/selection_stats.json',
            'summary.csv',
            'report.json',
        ):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for spec in run['eval_specs']:
            cname = spec['name']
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


def run_benchmark_and_score(output) -> dict:
    """Run 2-GPU benchmark (GPU 0 = MAP_div153, GPU 1 = MAP_div76), then score with drivevqa_eval."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    pending = [s for s in run['eval_specs'] if not _config_complete(root, s['name'], count, batch_size)]
    if pending:
        sched_path = root / 'shard_schedule.json'
        if len(pending) == 1:
            cname = pending[0]['name']
            shards = _split_chunks(count, batch_size, num_gpus=2)
            atomic_json(sched_path, dict(config=cname, shards=shards))
            assignments = [
                (r, cname, sum(min(batch_size, count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
        else:
            sched_path.unlink(missing_ok=True)
            assignments = [(int(s['gpu']), s['name'], count) for s in pending]
        _spawn_workers(root, 'benchmark', assignments, use_go_barrier=True)

    print('[report] Scoring with drivevqa_eval.score.score_rows & building ZIP...', flush=True)
    return build_report(root)
