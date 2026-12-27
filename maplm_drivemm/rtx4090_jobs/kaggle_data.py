"""Download the public MAPLM Kaggle snapshot into this job's scratch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
import random
import time

import requests

from ..data import resolve_file, retry_delay

KAGGLE_DATASET = 'cunmincut/maplm-v1-5'
KAGGLE_VERSION = 1
DOWNLOAD_URL = f'https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}'


def download_file(directory, name):
    target = directory / name
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + '.partial')
    for attempt in range(9):
        try:
            with requests.get(DOWNLOAD_URL, params={'datasetVersionNumber': KAGGLE_VERSION, 'fileName': name},
                              stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if 'text/html' in response.headers.get('Content-Type', ''):
                    raise RuntimeError('Kaggle returned an HTML login page instead of the public dataset file')
                with pending.open('wb') as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                if pending.stat().st_size == 0:
                    raise RuntimeError(f'Empty Kaggle file: {name}')
            pending.replace(target)
            return
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
            response = getattr(exc, 'response', None)
            if response is not None and response.status_code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 8:
                raise
            headers = response.headers if response is not None else {}
            delay = retry_delay(headers, min(attempt, 4)) + random.uniform(1, 10)
            print(f'Kaggle download retry {attempt + 1}/8 for {name} in {delay:.1f}s', flush=True)
            time.sleep(delay)


def stage_dataset(directory, paths, *, local_only=False):
    paths = sorted(set(paths))
    for name in paths:
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name or not name.startswith('data/'):
            raise ValueError(f'Invalid MAPLM path: {name}')
    if local_only:
        for name in paths:
            resolve_file(name, directory)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        for done, _ in enumerate(pool.map(lambda name: download_file(directory, name), paths), start=1):
            if done % 250 == 0 or done == len(paths):
                print(f'Kaggle MAPLM files ready: {done}/{len(paths)}', flush=True)
