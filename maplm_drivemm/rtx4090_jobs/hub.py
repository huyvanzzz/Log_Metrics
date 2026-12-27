"""Stage only the pinned files needed by one Prune2Drive allocation."""
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from pathlib import PurePosixPath
import random
import time

from huggingface_hub import hf_hub_download
from requests.exceptions import HTTPError

from ..data import DATASET, REVISION, resolve_file, retry_delay


def retry_hub(action, label):
    """Retry rate-limited calls, including a failed HEAD wrapped by huggingface_hub."""
    max_attempts = 9
    for attempt in range(max_attempts):
        try:
            return action()
        except HTTPError as exc:
            error = exc
            while error.response is None and isinstance(error.__cause__, HTTPError):
                error = error.__cause__
            if error.response is None or error.response.status_code != 429:
                raise
            if attempt + 1 == max_attempts:
                raise RuntimeError(f'Hugging Face HTTP 429 persisted for {label} after {max_attempts} attempts. '
                                   'Supply HF_TOKEN or a local snapshot.') from exc
            # Respect Retry-After and RateLimit even when they exceed the backoff cap.
            delay = retry_delay(error.response.headers, min(attempt, 4)) + random.uniform(1, 10)
            print(f'Hugging Face HTTP 429 ({label}), retry {attempt + 1}/{max_attempts - 1} in {delay:.1f}s', flush=True)
            time.sleep(delay)


def stage_dataset(directory, paths, *, local_only=False):
    """Fetch exact paths in pairs. A throttled pair pauses both workers before the next pair."""
    paths = sorted(set(paths))
    for name in paths:
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name or not name.startswith('data/'):
            raise ValueError(f'Invalid MAPLM path: {name}')
    if local_only:
        for name in paths:
            resolve_file(name, directory)
        print(f'Validated {len(paths)} local MAPLM files', flush=True)
        return

    def fetch(name):
        # A pinned local_dir hit is served without a new Hub request, including on retry.
        hf_hub_download(DATASET, name, repo_type='dataset', revision=REVISION, local_dir=directory)
        resolve_file(name, directory)

    with ThreadPoolExecutor(max_workers=2) as pool:
        def download_pair(pair):
            futures = [pool.submit(fetch, name) for name in pair]
            wait(futures)
            for future in futures:
                future.result()

        for offset in range(0, len(paths), 2):
            pair = paths[offset:offset + 2]
            done = offset + len(pair)
            retry_hub(partial(download_pair, pair), f'MAPLM files {offset + 1}-{done}/{len(paths)}')
            if done % 250 == 0 or done == len(paths):
                print(f'MAPLM files ready: {done}/{len(paths)}', flush=True)
