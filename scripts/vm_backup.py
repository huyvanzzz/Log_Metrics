"""Runs ON the Colab VM next to a `generate` job: copies a run to the mounted Google Drive every N minutes. Never touches the run itself.

  python3 vm_backup.py [RUN=full] [MINUTES=15]

What is saved (DST = /content/drive/MyDrive/drivelmm_o1_runs/RUN):
  predictions.jsonl     copied every time (append-only text, a few MB), finished lines only: a line the job is still writing is left out
  run.json, samples.json, merge.json, <RUN>.log, resources.json, scores.json   when they exist
  attn_chunks/rows_<first>_<last>_<time>.npz   ONLY the attention rows finished since the previous chunk (rows, attn_last, attn_mean).
    The two attention files are 0.9 GB each; copying them whole every 15 minutes would fill Drive with file revisions, chunks write every
    byte once (about 0.4 MB per sample). Rebuild: np.load every chunk, put `last` / `mean` at `rows` into two [4634,32,1536] float32 arrays.
Order matters: predictions.jsonl is read first and the attention rows are flushed before a prediction line is written, so every row listed in a
backed-up predictions.jsonl is also in the chunks. A chunk is written under a temporary name and renamed, so a half-written one is never a backup.
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else 'full'
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 15
SRC = os.environ.get('BACKUP_SRC', f'/content/runs/{RUN}')                    # the env vars are for the local test only
DST = os.environ.get('BACKUP_DST', f'/content/drive/MyDrive/drivelmm_o1_runs/{RUN}')
CHUNKS = f'{DST}/attn_chunks'
EXIT_FILE = os.environ.get('BACKUP_EXIT', f'/content/logs/{RUN}.exit')
SMALL = ['run.json', 'samples.json', 'merge.json', 'resources.json', 'scores.json']


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with open(f'{DST}/backup.log', 'a', encoding='utf-8') as handle:
        handle.write(line + '\n')


def copy_atomic(src, dst):
    shutil.copyfile(src, dst + '.tmp')
    os.replace(dst + '.tmp', dst)


def copy_complete_lines(src, dst):
    """Copy only the finished lines of the append-only predictions.jsonl (the job may be in the middle of writing the last one: a copy
    taken then ends in a cut-off line that RunStore cannot read). Returns the `row` of every copied line."""
    with open(src, 'rb') as handle:
        data = handle.read()
    lines = data.split(b'\n')
    lines.pop()                                              # what follows the last newline is empty or a line still being written
    kept, rows = [], []
    for line in lines:
        if not line.strip():
            continue
        rows.append(json.loads(line)['row'])                  # a finished line is valid JSON; anything else is a real error, not a cut
        kept.append(line)
    with open(dst + '.tmp', 'wb') as handle:
        handle.write(b''.join(line + b'\n' for line in kept))
    os.replace(dst + '.tmp', dst)
    return rows


def saved_rows():
    rows = set()
    for path in glob.glob(f'{CHUNKS}/rows_*.npz'):
        with np.load(path) as chunk:
            rows |= set(chunk['rows'].tolist())
    return rows


def once(saved):
    began = time.time()
    finished = os.path.exists(EXIT_FILE)                      # read first: the pass after the exit file appeared is the last one
    for name in SMALL:
        if os.path.exists(f'{SRC}/{name}'):
            copy_atomic(f'{SRC}/{name}', f'{DST}/{name}')
    run_log = os.environ.get('BACKUP_LOG', f'/content/logs/{RUN}.log')
    if os.path.exists(run_log):
        copy_atomic(run_log, f'{DST}/{RUN}.log')
    done = []
    if os.path.exists(f'{SRC}/predictions.jsonl'):
        done = copy_complete_lines(f'{SRC}/predictions.jsonl', f'{DST}/predictions.jsonl')      # snapshot BEFORE the attention rows are read
    new = sorted(set(done) - saved)
    if new:
        arrays = {name: np.load(f'{SRC}/{name}.npy', mmap_mode='r') for name in ('attn_last', 'attn_mean')}
        rows = np.array(new)
        path = f'{CHUNKS}/rows_{new[0]}_{new[-1]}_{int(time.time())}.npz'
        np.savez(path + '.tmp.npz', rows=rows, last=np.asarray(arrays['attn_last'][rows]), mean=np.asarray(arrays['attn_mean'][rows]))
        os.replace(path + '.tmp.npz', path)
        saved |= set(new)
    log(f'backup ok: {len(done)} predictions, {len(new)} new attention rows ({len(saved)} saved), {time.time() - began:.0f}s')
    return finished


def main():
    os.makedirs(CHUNKS, exist_ok=True)
    for stale in glob.glob(f'{CHUNKS}/*.tmp.npz'):
        os.remove(stale)
    saved = saved_rows()
    log(f'start: run {RUN}, every {MINUTES:g} min, {len(saved)} attention rows already on Drive')
    while True:
        try:
            if once(saved):
                log('the run has finished: final backup done')
                return
        except Exception as error:                              # a failed pass must not kill the loop: the next one retries
            log(f'backup FAILED: {type(error).__name__}: {error}')
        time.sleep(MINUTES * 60)


if __name__ == '__main__':
    main()
