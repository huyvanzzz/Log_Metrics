"""Notebook-facing steps: prepare -> launch (one worker per GPU) -> wait -> finalize. Rerunning any step resumes."""
import os
from pathlib import Path
import subprocess
import sys
import time

from internvl_benchmark.cache import CAMERAS, _json, _read
from . import cache as store
from .images import hash_images, resolve_images
from .sources import (EXPECTED_CONFIG, MODEL_FILES, MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, OFFICIAL_REPOSITORY,
                      PREPARED_ID, PREPARED_REVISION, PREPARED_SHA256, VENDORED, read_frames, resolve_model_files,
                      resolve_prepared)

GEOMETRY = (6, 729, 4096)
PIPELINE = dict(
    loading="PIL.Image.open(path).convert('RGB')",
    preprocessing=dict(processor='SigLipImageProcessor (official)', image_aspect_ratio='square', size=[384, 384],
                       resample='bicubic', rescale=1 / 255, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    feature='SigLIP so400m with the last encoder layer deleted, hidden_states[-1] (= penultimate layer, before '
            'post_layernorm), then mm_projector mlp2x_gelu',
    batching='one forward per frame: the 6 camera images together, as prepare_inputs_labels_for_multimodal does',
    compute_dtype='float16', storage_dtype='float16',
    token_layout='729 tokens per camera (27x27, row-major); the image_newline token DriveMM appends is NOT included',
    camera_order=list(CAMERAS),
)
_PROCESSES = {}


def prepare(output, *, image_input, model_input='', prepared_input='', commit_frames=8):
    """Resolve and check every input, then create or reopen the run. Returns the runconfig path."""
    files = resolve_model_files(model_input)
    frames = read_frames(resolve_prepared(prepared_input))
    resolved = resolve_images(frames, image_input)
    print(f'{len(frames)} frames, {len(resolved)} images found under {image_input}; hashing images...', flush=True)
    model = dict(id=MODEL_ID, revision=MODEL_REVISION, file_sha256=MODEL_FILES, config=EXPECTED_CONFIG,
                 official_code=dict(repository=OFFICIAL_REPOSITORY, commit=OFFICIAL_COMMIT,
                                    vendored={n: dict(path=p, sha256=h) for n, (p, h) in VENDORED.items()}))
    sources = dict(prepared_id=PREPARED_ID, prepared_revision=PREPARED_REVISION, prepared_sha256=PREPARED_SHA256)
    images = dict(origin='local folder (Kaggle input); no download', sha256=hash_images(resolved))
    path = store.initialize(output, frames, geometry=GEOMETRY, model=model, sources=sources, images=images,
                            pipeline=PIPELINE)
    # Machine-specific locations live outside the identity, so another machine can resume or validate.
    _json(Path(output) / 'execution.json', dict(model_files={k: str(v) for k, v in files.items()},
                                               images={k: str(v) for k, v in resolved.items()},
                                               commit_frames=int(commit_frames)))
    done = len(store.committed(path))
    print(f'Run {Path(output).resolve()}: {done}/{len(frames)} frames already committed.')
    return path


def _alive(pid):
    process = _PROCESSES.get(pid)
    if process is not None:
        return process.poll() is None
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    stat = Path(f'/proc/{pid}/stat')
    return not (stat.exists() and stat.read_text().rsplit(')', 1)[-1].split()[0] == 'Z')


def _recorded_pids(root):
    return [_read(p)['pid'] for p in sorted(root.glob('cache_worker[0-9]*.json'))]


def launch(config_path, gpus=None):
    """Split the frames not yet committed across the GPUs and start one worker each. Returns the worker PIDs."""
    config = store.read_config(config_path)
    root = Path(config['output'])
    if (root / 'manifest.json').exists():
        print('Cache already finalized; nothing to launch.')
        return []
    if any(_alive(pid) for pid in _recorded_pids(root)):
        raise RuntimeError('Workers are still running; rerun the wait cell instead.')
    if gpus is None:
        import torch
        gpus = torch.cuda.device_count()
    if gpus < 1:
        raise RuntimeError('No GPU visible')
    done = store.committed(config)
    pending = [r for r in range(config['shape'][0]) if r not in done]
    for old in list(root.glob('assignment-*.json')) + list(root.glob('status-*.json')) + list(root.glob('cache_worker*.json')):
        old.unlink()
    if not pending:
        print('All frames are committed; run wait() to finalize.')
        return []
    pids = []
    for worker in range(min(gpus, len(pending))):
        _json(root / f'assignment-{worker}.json', dict(rows=pending[worker::gpus]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(worker))
        with (root / f'worker-{worker}.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, '-m', 'drivemm_cache.worker', '--config', str(config_path),
                                        '--worker', str(worker)], stdout=log, stderr=subprocess.STDOUT, env=env,
                                       cwd=str(Path(__file__).resolve().parent.parent))
        _PROCESSES[process.pid] = process
        _json(root / f'cache_worker{worker}.json', dict(pid=process.pid, log=str(root / f'worker-{worker}.log')))
        pids.append(process.pid)
    return pids


def wait(config_path, poll=2.0):
    """Show progress until every worker finishes, then finalize and validate. Rerun after an interruption to reconnect."""
    from tqdm.auto import tqdm
    config = store.read_config(config_path)
    root = Path(config['output'])
    if (root / 'manifest.json').exists():
        return store.validate(root)
    total = config['shape'][0]
    workers = sorted(int(p.stem.split('-')[1]) for p in root.glob('assignment-*.json'))
    bar = tqdm(total=total, desc='Frames', unit='frame')
    try:
        while True:
            committed = sum(len(_read(p)['rows']) for p in (root / 'receipts').glob('*.json'))
            bar.update(committed - bar.n)
            states = {w: (_read(root / f'status-{w}.json') if (root / f'status-{w}.json').exists() else {}) for w in workers}
            failed = [s for s in states.values() if s.get('state') == 'error']
            if failed:
                raise RuntimeError(f"Worker failed: {failed[0]['error']} (log: {failed[0]['log']}). Fix it, then launch "
                                   'again: committed frames are kept.')
            if committed == total or all(s.get('state') == 'complete' for s in states.values()):
                break
            pids = _recorded_pids(root)
            if pids and not any(_alive(pid) for pid in pids):
                raise RuntimeError('Workers exited without finishing; see worker-*.log, then launch again to resume.')
            time.sleep(poll)
    finally:
        bar.close()
    runtime = dict(workers={w: s.get('environment') for w, s in states.items()})
    manifest = store.finalize(config, runtime=runtime)
    print(f"Finalized: {manifest['shape']} fp16, max |x| = {manifest['max_abs']:.1f}, sha256 {manifest['features_sha256'][:16]}")
    return manifest
