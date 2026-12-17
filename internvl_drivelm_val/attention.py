"""Full 24-layer replay attention cache (P_last + prior_q) for DriveLM Official Val."""
import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, atomic_jsonl, identity, read_json, read_jsonl
from .data import LAYERS, VISUAL


def _fsync_path(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _validate_attention_dir(folder: Path, expected_count: int) -> None:
    expected_shape = (expected_count, LAYERS, VISUAL)
    for name in ('attention.npy', 'prior_q.npy'):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing {name} in {folder}')
        arr = np.load(str(path), mmap_mode='r')
        try:
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f'{name} shape mismatch: expected {expected_shape}, got {tuple(arr.shape)}'
                )
            if arr.dtype != np.float32:
                raise ValueError(f'{name} dtype mismatch: expected float32, got {arr.dtype}')
            chunk = 256
            for start in range(0, expected_count, chunk):
                if not np.isfinite(arr[start:start + chunk]).all():
                    raise ValueError(f'Non-finite values in {name} near row {start}')
        finally:
            del arr


def _locate_external_attention(val_attn_input: str) -> Path:
    root = Path(val_attn_input)
    if not root.exists():
        raise FileNotFoundError(f'val_attn_input does not exist: {root}')
    for candidate in (root, root / 'val_attention_cache'):
        if (candidate / 'attention.npy').is_file() and (candidate / 'prior_q.npy').is_file():
            return candidate.resolve()
    matches = sorted(
        p.parent.resolve()
        for p in root.rglob('attention.npy')
        if (p.parent / 'prior_q.npy').is_file()
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous attention cache directories under {root}: {[str(m) for m in matches]}')
    raise FileNotFoundError(f'Could not locate attention.npy and prior_q.npy under {root}')


def _sample_records(rows: list[dict]) -> list[dict]:
    return [
        {
            'row_index': int(row.get('row_index', i)),
            'id': str(row['id']),
            'feature_index': int(row['feature_index']),
            'prompt_length': int(row.get('prompt_length', len(row.get('input_ids', [])))),
            'img_end': int(row['img_end']) if 'img_end' in row else None,
            'prior_pos': int(row['prior_pos']) if 'prior_pos' in row else None,
        }
        for i, row in enumerate(rows)
    ]


def _unpack_collector_output(result, batch_len: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(result, dict):
        attn = result['attention'] if 'attention' in result else result['last']
        prior = result['prior_q']
    elif isinstance(result, (tuple, list)) and len(result) == 2:
        attn, prior = result
    else:
        raise ValueError('collector_fn must return (attention, prior_q) or dict with attention/prior_q')
    attn_arr = np.asarray(attn, dtype=np.float32)
    prior_arr = np.asarray(prior, dtype=np.float32)
    expected = (batch_len, LAYERS, VISUAL)
    if tuple(attn_arr.shape) != expected or tuple(prior_arr.shape) != expected:
        raise ValueError(
            f'collector_fn batch shape mismatch: expected {expected}, '
            f'got attention={tuple(attn_arr.shape)}, prior_q={tuple(prior_arr.shape)}'
        )
    if not np.isfinite(attn_arr).all() or not np.isfinite(prior_arr).all():
        raise ValueError('Non-finite values returned by collector_fn')
    return attn_arr, prior_arr


def _shard_indices(count: int, rank: int, world_size: int) -> list[int]:
    return list(range(rank, count, world_size))


def _run_attention_worker(
    attn_dir: Path,
    cache_dir: Path,
    model_dir: str,
    rank: int,
    world_size: int,
    batch_size: int,
) -> None:
    import torch
    from internvl_analysis.checkpoint import load_merged
    from internvl_analysis.collector import collect_replay_attention
    from internvl_benchmark.adapter import fuse_and_compact

    attn_dir = Path(attn_dir)
    cache_dir = Path(cache_dir)
    rows = read_jsonl(attn_dir / 'rows_input.jsonl')
    indices = _shard_indices(len(rows), rank, world_size)
    shard_ids_sha = identity([rows[i]['id'] for i in indices])

    done_path = attn_dir / f'shard_rank{rank}_done.json'
    attn_shard_path = attn_dir / f'shard_rank{rank}_attention.npy'
    prior_shard_path = attn_dir / f'shard_rank{rank}_prior_q.npy'
    prog_path = attn_dir / f'shard_rank{rank}_progress.json'

    if done_path.is_file():
        done = read_json(done_path)
        if done.get('count') == len(indices) and done.get('ids_sha256') == shard_ids_sha:
            if attn_shard_path.is_file() and prior_shard_path.is_file():
                return

    shape = (len(indices), LAYERS, VISUAL)
    completed = 0
    if prog_path.is_file() and attn_shard_path.is_file() and prior_shard_path.is_file():
        prog = read_json(prog_path)
        if prog.get('ids_sha256') == shard_ids_sha and prog.get('count') == len(indices):
            completed = int(prog.get('completed', 0))
            attn_mm = np.lib.format.open_memmap(str(attn_shard_path), mode='r+', dtype=np.float32, shape=shape)
            prior_mm = np.lib.format.open_memmap(str(prior_shard_path), mode='r+', dtype=np.float32, shape=shape)
        else:
            attn_mm = np.lib.format.open_memmap(str(attn_shard_path), mode='w+', dtype=np.float32, shape=shape)
            prior_mm = np.lib.format.open_memmap(str(prior_shard_path), mode='w+', dtype=np.float32, shape=shape)
    else:
        attn_mm = np.lib.format.open_memmap(str(attn_shard_path), mode='w+', dtype=np.float32, shape=shape)
        prior_mm = np.lib.format.open_memmap(str(prior_shard_path), mode='w+', dtype=np.float32, shape=shape)

    projected_arr = np.load(str(cache_dir / 'projected.npy'), mmap_mode='r')
    model = None
    layer_ids = list(range(LAYERS))
    try:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        model = load_merged(str(model_dir), device)
        for local in tqdm(
            range(completed, len(indices), batch_size),
            initial=completed // max(batch_size, 1),
            total=(len(indices) + batch_size - 1) // max(batch_size, 1),
            desc=f'Attention GPU {rank}',
            unit='batch',
        ):
            batch_ids = indices[local:local + batch_size]
            batch_rows = [rows[i] for i in batch_ids]
            projected = [projected_arr[int(r['feature_index'])] for r in batch_rows]
            fused = fuse_and_compact(model, batch_rows, projected, topk=False)
            width = int(fused['attention_mask'].shape[1])

            image_positions = []
            prior_queries = []
            last_queries = []
            for row in batch_rows:
                length = len(row['input_ids'])
                offset = width - length
                image_positions.append([offset + int(p) for p in row['image_positions']])
                prior_queries.append([offset + int(row['prior_pos'])])
                last_queries.append([offset + length - 1])

            attn_out = collect_replay_attention(
                model,
                fused,
                prior_queries,
                image_positions=image_positions,
                layer_ids=layer_ids,
                query_groups={'last': last_queries},
            )
            raw_q = attn_out['visual'].detach().cpu().numpy().astype(np.float32, copy=False)
            raw_p_last = attn_out['targets']['last'].detach().cpu().numpy().astype(np.float32, copy=False)

            end = local + len(batch_rows)
            attn_mm[local:end] = raw_p_last
            prior_mm[local:end] = raw_q
            attn_mm.flush()
            prior_mm.flush()
            _fsync_path(attn_shard_path)
            _fsync_path(prior_shard_path)
            atomic_json(
                prog_path,
                {
                    'rank': rank,
                    'world_size': world_size,
                    'completed': end,
                    'count': len(indices),
                    'ids_sha256': shard_ids_sha,
                },
            )
            del fused, attn_out, raw_q, raw_p_last
        attn_mm.flush()
        prior_mm.flush()
        _fsync_path(attn_shard_path)
        _fsync_path(prior_shard_path)
    finally:
        del attn_mm, prior_mm, projected_arr
        if model is not None:
            model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    atomic_json(
        done_path,
        {
            'rank': rank,
            'world_size': world_size,
            'indices': indices,
            'count': len(indices),
            'ids_sha256': shard_ids_sha,
        },
    )
    prog_path.unlink(missing_ok=True)


def _merge_shards(attn_dir: Path, rows: list[dict], world_size: int, ids_sha256: str) -> None:
    count = len(rows)
    shape = (count, LAYERS, VISUAL)
    attn_tmp = attn_dir / 'attention.tmp.npy'
    prior_tmp = attn_dir / 'prior_q.tmp.npy'
    attn_final = attn_dir / 'attention.npy'
    prior_final = attn_dir / 'prior_q.npy'

    merged_attn = np.lib.format.open_memmap(str(attn_tmp), mode='w+', dtype=np.float32, shape=shape)
    merged_prior = np.lib.format.open_memmap(str(prior_tmp), mode='w+', dtype=np.float32, shape=shape)
    seen = np.zeros(count, dtype=bool)
    try:
        for rank in range(world_size):
            done = read_json(attn_dir / f'shard_rank{rank}_done.json')
            shard_idx = done['indices']
            s_attn = np.load(str(attn_dir / f'shard_rank{rank}_attention.npy'), mmap_mode='r')
            s_prior = np.load(str(attn_dir / f'shard_rank{rank}_prior_q.npy'), mmap_mode='r')
            try:
                for local_i, global_i in enumerate(shard_idx):
                    merged_attn[global_i] = s_attn[local_i]
                    merged_prior[global_i] = s_prior[local_i]
                    seen[global_i] = True
            finally:
                del s_attn, s_prior
        if not seen.all():
            raise RuntimeError('Merged attention shards did not cover all rows')
        merged_attn.flush()
        merged_prior.flush()
        _fsync_path(attn_tmp)
        _fsync_path(prior_tmp)
    finally:
        del merged_attn, merged_prior

    os.replace(attn_tmp, attn_final)
    os.replace(prior_tmp, prior_final)
    _validate_attention_dir(attn_dir, count)
    atomic_jsonl(attn_dir / 'samples.jsonl', _sample_records(rows))
    atomic_json(
        attn_dir / 'meta.json',
        {
            'complete': True,
            'count': count,
            'layers': LAYERS,
            'visual_tokens': VISUAL,
            'layer_ids': list(range(LAYERS)),
            'dtype': 'float32',
            'ids_sha256': ids_sha256,
        },
    )

    for rank in range(world_size):
        for suffix in ('attention.npy', 'prior_q.npy', 'done.json', 'progress.json'):
            (attn_dir / f'shard_rank{rank}_{suffix}').unlink(missing_ok=True)
    (attn_dir / 'rows_input.jsonl').unlink(missing_ok=True)


def build_or_load_val_attention(
    attn_dir: Path,
    rows: list[dict],
    cache_dir: Path,
    model_dir: str,
    *,
    val_attn_input: str = '',
    batch_size: int = 4,
    num_gpus: int = 2,
    collector_fn=None,
) -> Path:
    """Load an external 24-layer attention cache or extract it across GPUs (or mock collector_fn)."""
    count = len(rows)
    if count == 0:
        raise ValueError('rows must be non-empty')
    if batch_size < 1:
        raise ValueError('batch_size must be >= 1')
    ids_sha256 = identity([str(r['id']) for r in rows])

    if val_attn_input and str(val_attn_input).strip():
        ext_dir = _locate_external_attention(val_attn_input)
        _validate_attention_dir(ext_dir, count)
        ext_meta = ext_dir / 'meta.json'
        if ext_meta.is_file():
            meta = read_json(ext_meta)
            if meta.get('ids_sha256') is not None and meta['ids_sha256'] != ids_sha256:
                raise ValueError('External attention cache ids_sha256 does not match current rows')
        return ext_dir

    attn_dir = Path(attn_dir)
    meta_path = attn_dir / 'meta.json'
    if meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get('complete') is True:
            if meta.get('count') != count or meta.get('ids_sha256') != ids_sha256:
                raise ValueError(
                    'Existing val_attention_cache meta.json does not match current rows'
                )
            _validate_attention_dir(attn_dir, count)
            return attn_dir

    attn_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir)

    if collector_fn is not None:
        shape = (count, LAYERS, VISUAL)
        attn_tmp = attn_dir / 'attention.tmp.npy'
        prior_tmp = attn_dir / 'prior_q.tmp.npy'
        attn_mm = np.lib.format.open_memmap(str(attn_tmp), mode='w+', dtype=np.float32, shape=shape)
        prior_mm = np.lib.format.open_memmap(str(prior_tmp), mode='w+', dtype=np.float32, shape=shape)
        try:
            for start in range(0, count, batch_size):
                batch_rows = rows[start:start + batch_size]
                batch_attn, batch_prior = _unpack_collector_output(
                    collector_fn(batch_rows, cache_dir), len(batch_rows)
                )
                end = start + len(batch_rows)
                attn_mm[start:end] = batch_attn
                prior_mm[start:end] = batch_prior
            attn_mm.flush()
            prior_mm.flush()
            _fsync_path(attn_tmp)
            _fsync_path(prior_tmp)
        finally:
            del attn_mm, prior_mm

        os.replace(attn_tmp, attn_dir / 'attention.npy')
        os.replace(prior_tmp, attn_dir / 'prior_q.npy')
        _validate_attention_dir(attn_dir, count)
        atomic_jsonl(attn_dir / 'samples.jsonl', _sample_records(rows))
        atomic_json(
            meta_path,
            {
                'complete': True,
                'count': count,
                'layers': LAYERS,
                'visual_tokens': VISUAL,
                'layer_ids': list(range(LAYERS)),
                'dtype': 'float32',
                'ids_sha256': ids_sha256,
            },
        )
        return attn_dir

    # Default GPU path: spawn isolated subprocess workers (0 GPU VRAM in parent process).
    world_size = max(1, min(int(num_gpus), count))
    atomic_jsonl(attn_dir / 'rows_input.jsonl', rows)

    repo_root = str(Path(__file__).resolve().parent.parent)
    procs: list[tuple[int, subprocess.Popen, Path]] = []
    log_handles = []
    try:
        for rank in range(world_size):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
            env['PYTHONPATH'] = os.pathsep.join(
                [repo_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
            )
            log_path = attn_dir / f'worker_rank{rank}.log'
            handle = log_path.open('a', encoding='utf-8')
            log_handles.append(handle)
            cmd = [
                sys.executable,
                '-m',
                'internvl_drivelm_val.attention',
                '--attn-dir',
                str(attn_dir),
                '--cache-dir',
                str(cache_dir),
                '--model-dir',
                str(model_dir),
                '--rank',
                str(rank),
                '--world-size',
                str(world_size),
                '--batch-size',
                str(batch_size),
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
            procs.append((rank, proc, log_path))

        failures = []
        for rank, proc, log_path in procs:
            rc = proc.wait()
            if rc != 0:
                failures.append((rank, rc, log_path))
        if failures:
            details = ', '.join(f'rank {r} rc={rc} (log: {lp})' for r, rc, lp in failures)
            raise RuntimeError(f'Attention extraction worker(s) failed: {details}')
    except BaseException:
        for _, proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        raise
    finally:
        for handle in log_handles:
            handle.close()

    _merge_shards(attn_dir, rows, world_size, ids_sha256)
    return attn_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='Extract 24-layer replay attention shard.')
    parser.add_argument('--attn-dir', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--world-size', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args(argv)
    _run_attention_worker(
        Path(args.attn_dir),
        Path(args.cache_dir),
        args.model_dir,
        args.rank,
        args.world_size,
        args.batch_size,
    )


if __name__ == '__main__':
    main()
