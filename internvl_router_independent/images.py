"""Pinned image downloads with checksum resume and a shared HTTP cooldown."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import math
from pathlib import Path, PurePosixPath
import shutil
import threading
import time

from internvl_benchmark.cache import _paths
from internvl_benchmark.store import atomic_json, read_json

# Same pinned image source as internvl_lora.sources; no dataset revision changes.
IMAGE_ID = 'minhdang0901/drivelm-nuscenes-v1-0'
IMAGE_REVISION = '6c4336a5279eaba3f3dfc5b525cc6ba57d55d61a'


def retry_after_seconds(value, fallback, now=None):
    """Accept Retry-After delay-seconds or an HTTP date; never shorten it."""
    try:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid Retry-After')
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            seconds = max(0., (date-(now or datetime.now(timezone.utc))).total_seconds())
        except (TypeError, ValueError, OverflowError, AttributeError):
            seconds = float(fallback)
    return max(1., seconds)


class Cooldown:
    """A 429 pauses every worker, not only the thread receiving the response."""
    def __init__(self, stop, *, clock=time.monotonic):
        self.stop, self.clock = stop, clock
        self.lock = threading.Lock()
        self.deadline = 0.

    def defer(self, seconds):
        with self.lock:
            self.deadline = max(self.deadline, self.clock()+seconds)

    def wait(self):
        while not self.stop.is_set():
            with self.lock:
                remaining = self.deadline-self.clock()
            if remaining <= 0:
                return
            self.stop.wait(min(remaining, 30.))
        raise RuntimeError('Image downloads stopped; verified files remain available for resume')


def _http_error(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        response = getattr(exc, 'response', None)
        if response is not None:
            headers = getattr(response, 'headers', {}) or {}
            value = next((v for k, v in headers.items() if k.lower() == 'retry-after'), None)
            return getattr(response, 'status_code', None), value
        exc = exc.__cause__ or exc.__context__
    return None, None


def _retry(operation, gate, retries, label):
    for attempt in range(retries+1):
        gate.wait()
        try:
            return operation()
        except Exception as exc:
            status, retry_after = _http_error(exc)
            if status not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(f'{label} failed ({type(exc).__name__}, HTTP {status}); '
                                   'verified images are preserved; rerun the cache cell to resume') from exc
            delay = retry_after_seconds(retry_after, min(300., 60.*2**min(attempt, 3)))
            gate.defer(delay)
            print(f'HTTP {status}: pausing ALL image workers for at least {delay:.0f}s; '
                  f'retry {attempt+1}/{retries} · {label}', flush=True)


def valid_image(path, metadata):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != metadata['size']:
        return False
    if metadata.get('sha256'):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == metadata['sha256']
    value = path.read_bytes()
    return hashlib.sha1(b'blob '+str(len(value)).encode()+b'\0'+value).hexdigest() == metadata['blob_id']


def _safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name:
        raise ValueError('Unsafe image path: '+name)
    return path.as_posix()


def _source(raw_paths, destination, gate, retries, token, reuse_roots=()):
    receipt = destination/'image_source.json'
    if not receipt.exists():
        for old_root in reuse_roots:
            old_receipt = Path(old_root)/'image_source.json'
            if old_receipt.exists():
                old = read_json(old_receipt)
                if (old.get('repo') == IMAGE_ID and old.get('revision') == IMAGE_REVISION and
                        set(raw_paths) <= old.get('mapping', {}).keys()):
                    atomic_json(receipt, old)
                    break
    if receipt.exists():
        source = read_json(receipt)
        if source.get('repo') != IMAGE_ID or source.get('revision') != IMAGE_REVISION:
            raise ValueError('Image directory belongs to another pinned dataset')
        if set(raw_paths) <= source['mapping'].keys():
            return source
    from huggingface_hub import HfApi
    info = _retry(lambda: HfApi(token=token).repo_info(IMAGE_ID, repo_type='dataset',
                   revision=IMAGE_REVISION, files_metadata=True), gate, retries, 'Image metadata')
    if info.sha != IMAGE_REVISION:
        raise ValueError('Image revision mismatch')
    available = {f.rfilename: f for f in info.siblings}
    mapping, files = {}, {}
    for raw in raw_paths:
        candidates = {raw, raw.removeprefix('data/'), raw.removeprefix('data/nuscenes/'),
                      'nuscenes/'+raw.removeprefix('data/')}
        matches = sorted(candidates.intersection(available))
        if len(matches) != 1:
            raise ValueError('Ambiguous/missing pinned image mapping: '+raw)
        name = _safe_name(matches[0])
        mapping[raw] = name
        meta = available[name]
        lfs = getattr(meta, 'lfs', None)
        sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
        blob = getattr(meta, 'blob_id', None)
        if not sha and not blob:
            raise ValueError('Missing checksum for pinned image: '+name)
        files[name] = dict(size=int(meta.size), sha256=sha, blob_id=blob)
    source = dict(repo=IMAGE_ID, revision=IMAGE_REVISION, mapping=mapping, files=files)
    atomic_json(receipt, source)
    return source


def resolve_images(frames, image_input, destination, download_workers=2, *, max_retries=8, reuse_roots=()):
    """Verify existing/local/reusable images and download only missing/corrupt files.

    Destination is stable across notebook source versions. Source metadata is
    cached there too, allowing a completed local set to resume without API calls.
    """
    if type(download_workers) is not int or not 1 <= download_workers <= 4:
        raise ValueError('IMAGE_DOWNLOAD_WORKERS must be an integer in 1..4')
    if type(max_retries) is not int or not 0 <= max_retries <= 30:
        raise ValueError('IMAGE_DOWNLOAD_RETRIES must be an integer in 0..30')
    from filelock import FileLock
    from huggingface_hub import get_token, hf_hub_download
    from tqdm.auto import tqdm
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    root = Path(image_input) if image_input else destination
    if not root.is_dir():
        raise FileNotFoundError('IMAGE_INPUT directory does not exist: '+str(root))
    raw_paths = list(dict.fromkeys(raw for frame in frames for raw in _paths(frame)))
    if isinstance(reuse_roots, (str, Path)):
        reuse_roots = (reuse_roots,)
    reuse_roots = tuple(reuse_roots)
    stop = threading.Event()
    gate = Cooldown(stop)
    token = get_token()
    with FileLock(str(destination/'image_download.lock'), timeout=0):
        source = _source(raw_paths, destination, gate, max_retries, token,
                         (root, *reuse_roots))
        mapping = {raw: _safe_name(source['mapping'][raw]) for raw in raw_paths}
        names = sorted(set(mapping.values()))
        metadata = source['files']
        missing, reused = [], 0
        for name in tqdm(names, desc='Verify/resume pinned images', unit='img'):
            target = root/name
            if valid_image(target, metadata[name]):
                continue
            if not image_input:
                for old_root in reuse_roots:
                    old = Path(old_root)/name
                    if old.resolve() != target.resolve() and valid_image(old, metadata[name]):
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(old, target)
                        if not valid_image(target, metadata[name]):
                            raise ValueError('Reused image checksum mismatch: '+name)
                        reused += 1
                        break
                else:
                    missing.append(name)
            else:
                missing.append(name)
        if image_input and missing:
            raise ValueError('IMAGE_INPUT misses a valid pinned image: '+missing[0])
        required = sum(metadata[n]['size'] for n in missing)
        if shutil.disk_usage(root).free < required:
            raise OSError('Insufficient image directory space')
        completed = len(names)-len(missing)
        progress_path = destination/'image_progress.json'

        def progress():
            atomic_json(progress_path, dict(repo=IMAGE_ID, revision=IMAGE_REVISION, total=len(names),
                        verified=completed, remaining=len(names)-completed, image_directory=str(root),
                        complete=completed == len(names)))

        progress()
        print(f'Images: {completed}/{len(names)} verified ({reused} reused); '
              f'{len(missing)} to download, workers={download_workers}, '
              f'HF token={"configured" if token else "not found (set Kaggle Secret HF_TOKEN)"}', flush=True)
        if not missing:
            return {raw: root/name for raw, name in mapping.items()}
        pending, lock = iter(missing), threading.Lock()
        with tqdm(total=len(names), initial=completed, desc='Pinned HF images', unit='img') as bar:
            def worker():
                nonlocal completed
                try:
                    while not stop.is_set():
                        with lock:
                            name = next(pending, None)
                        if name is None:
                            return
                        def download():
                            if valid_image(root/name, metadata[name]):
                                return
                            hf_hub_download(IMAGE_ID, name, repo_type='dataset', revision=IMAGE_REVISION,
                                            local_dir=str(root), token=token, force_download=(root/name).exists())
                            if not valid_image(root/name, metadata[name]):
                                raise ValueError('Downloaded image checksum mismatch: '+name)
                        _retry(download, gate, max_retries, name)
                        with lock:
                            completed += 1
                            progress()
                            bar.update(1)
                except BaseException:
                    stop.set()  # interrupt peers waiting in the shared cooldown
                    raise
            with ThreadPoolExecutor(max_workers=min(download_workers, len(missing))) as pool:
                futures = [pool.submit(worker) for _ in range(min(download_workers, len(missing)))]
                try:
                    for future in as_completed(futures):
                        future.result()
                except BaseException as exc:
                    stop.set()
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    raise RuntimeError(f'{exc} | {completed}/{len(names)} verified. '
                                       f'Rerun with the same image directory: {root}') from exc
        return {raw: root/name for raw, name in mapping.items()}
