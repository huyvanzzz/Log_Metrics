"""Rebuild a run folder from the Google Drive backup that scripts/vm_backup.py wrote, so `generate` can carry on where the lost runtime stopped.

  python3 restore_run.py --drive DIR_ON_DRIVE --out NEW_RUN_DIR [--report-only] [--compare-with LIVE_RUN_DIR]

Works on the Colab VM or on a PC (numpy only). It writes into NEW_RUN_DIR: run.json, samples.json, merge.json, resources.json (copied),
predictions.jsonl (finished rows only) and attn_last.npy / attn_mean.npy ([rows, layers, image_tokens] float32, rebuilt from the chunks).
Then `generate --out NEW_RUN_DIR` (the `full` step of colab_partB.sh) resumes: RunStore skips every row listed in predictions.jsonl.

Rules (the backup can be incomplete: Drive writes are buffered, the last chunk may be half uploaded, the job may have been cut mid-line):
  * a row is restored only if its prediction line AND its attention row (from a readable chunk) both exist; any other prediction is dropped so
    that sample is generated again;
  * a chunk that cannot be read, has the wrong shape or holds non-finite values is skipped with a warning (its rows are regenerated);
  * a cut-off LAST line of predictions.jsonl is ignored, a broken line anywhere else is an error;
  * the same row in two chunks must hold the same numbers;
  * it never writes into a folder that already has predictions.jsonl or attn_*.npy, so it cannot damage a run;
  * --compare-with LIVE_RUN_DIR checks every restored row against the files of a run that is still going (bit-equal); use it with a scratch --out.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

COPIED = ('run.json', 'samples.json', 'merge.json', 'resources.json')
ATTN = ('attn_last', 'attn_mean')


class RestoreError(Exception):
    pass


def read_predictions(path, ids):
    """{row: line bytes} of the finished lines; a cut last line is dropped, any other broken line is an error."""
    data = open(path, 'rb').read()
    pieces = data.split(b'\n')
    tail = pieces.pop()                                       # b'' when the file ends with a newline, otherwise a line being written
    lines = {}
    for number, line in enumerate(pieces, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            raise RestoreError(f'{path} line {number} is not valid JSON ({error})') from error
        row = record['row']
        if not 0 <= row < len(ids) or ids[row] != record['id']:
            raise RestoreError(f'{path} line {number}: row {row} / id {record["id"]!r} does not match samples.json')
        lines[row] = line
    return lines, bool(tail.strip())


def read_chunk_rows(path, layers, tokens):
    """The rows a chunk holds, or None (with the reason) when it cannot be used."""
    try:
        with np.load(path) as chunk:
            rows, last, mean = chunk['rows'], chunk['last'], chunk['mean']
        shape = (len(rows), layers, tokens)
        if last.shape != shape or mean.shape != shape:
            return None, f'shape {last.shape}/{mean.shape}, expected {shape}'
        if not (np.isfinite(last).all() and np.isfinite(mean).all()):
            return None, 'contains non-finite values'
        return rows.tolist(), None
    except Exception as error:                                # truncated / corrupt zip, missing array, ...
        return None, f'{type(error).__name__}: {error}'


def restore(drive, out, report_only=False, compare_with=None, log=print):
    drive, out = str(drive), str(out)
    identity = json.load(open(f'{drive}/run.json', encoding='utf-8'))
    rows, layers, tokens = identity['rows'], identity['layers'], identity['image_tokens']
    ids = json.load(open(f'{drive}/samples.json', encoding='utf-8'))
    if len(ids) != rows:
        raise RestoreError(f'samples.json has {len(ids)} ids, run.json says {rows} rows')
    report = dict(rows=rows, warnings=[])

    lines, cut_tail = read_predictions(f'{drive}/predictions.jsonl', ids) if os.path.exists(f'{drive}/predictions.jsonl') else ({}, False)
    report['predictions_on_drive'] = len(lines)
    if cut_tail:
        report['warnings'].append('the last line of predictions.jsonl was cut off and is ignored')

    usable, skipped = [], []
    for path in sorted(glob.glob(f'{drive}/attn_chunks/rows_*.npz')):
        chunk_rows, reason = read_chunk_rows(path, layers, tokens)
        if chunk_rows is None:
            skipped.append((os.path.basename(path), reason))
            report['warnings'].append(f'chunk {os.path.basename(path)} skipped: {reason}')
        else:
            usable.append((path, chunk_rows))
    have_attention = {row for _, chunk_rows in usable for row in chunk_rows}
    keep = sorted(set(lines) & have_attention)
    report.update(chunks_used=len(usable), chunks_skipped=skipped, restored=len(keep), remaining=rows - len(keep),
                  dropped_without_attention=sorted(set(lines) - have_attention), attention_without_prediction=len(have_attention - set(lines)))
    log(f'restore: {len(keep)}/{rows} rows can be restored; {len(report["dropped_without_attention"])} predictions dropped (no attention), '
        f'{len(skipped)} chunks skipped, {rows - len(keep)} rows left to generate')
    for warning in report['warnings']:
        log(f'  warning: {warning}')
    if report_only:
        return report

    if os.path.exists(f'{out}/predictions.jsonl') or glob.glob(f'{out}/attn_*.npy'):
        raise RestoreError(f'{out} already holds a run (predictions.jsonl / attn_*.npy): refusing to write into it')
    os.makedirs(out, exist_ok=True)
    for name in COPIED:
        if os.path.exists(f'{drive}/{name}'):
            shutil.copyfile(f'{drive}/{name}', f'{out}/{name}')
    keep_set = set(keep)
    arrays = {name: np.lib.format.open_memmap(f'{out}/{name}.npy', mode='w+', dtype=np.float32, shape=(rows, layers, tokens)) for name in ATTN}
    filled = set()
    for path, chunk_rows in usable:
        with np.load(path) as chunk:
            for position, row in enumerate(chunk_rows):
                if row not in keep_set:
                    continue
                for name, key in (('attn_last', 'last'), ('attn_mean', 'mean')):
                    value = chunk[key][position]
                    if row in filled and not np.array_equal(arrays[name][row], value):
                        raise RestoreError(f'row {row} is in two chunks with different {name} values')
                    arrays[name][row] = value
                filled.add(row)
    for array in arrays.values():
        array.flush()
    with open(f'{out}/predictions.jsonl.tmp', 'wb') as handle:
        handle.write(b''.join(line + b'\n' for row, line in lines.items() if row in keep_set))                     # file order of the original
    os.replace(f'{out}/predictions.jsonl.tmp', f'{out}/predictions.jsonl')
    assert filled == keep_set

    if compare_with:
        report['compare'] = compare(out, compare_with, keep, arrays, lines)
        log(f'compare with {compare_with}: ' + json.dumps(report['compare']))
    return report


def compare(out, live, keep, arrays, lines):
    """Every restored row against the files of the run that is still going (bit-equal attention, identical prediction line)."""
    live_arrays = {name: np.load(f'{live}/{name}.npy', mmap_mode='r') for name in ATTN}
    live_lines = {}
    for line in open(f'{live}/predictions.jsonl', 'rb').read().split(b'\n')[:-1]:
        if line.strip():
            live_lines[json.loads(line)['row']] = line
    wrong_attention = [row for row in keep if any(not np.array_equal(arrays[name][row], live_arrays[name][row]) for name in ATTN)]
    wrong_line = [row for row in keep if live_lines.get(row) != lines[row]]
    return dict(rows_compared=len(keep), attention_differs=len(wrong_attention), prediction_differs=len(wrong_line))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--drive', required=True, help='backup folder (MyDrive/drivelmm_o1_runs/full)')
    parser.add_argument('--out', required=True, help='run folder to build (must not hold a run yet)')
    parser.add_argument('--report-only', action='store_true', help='only say what could be restored, write nothing')
    parser.add_argument('--compare-with', help='folder of a run that is still running: check every restored row against it')
    args = parser.parse_args(argv)
    try:
        report = restore(args.drive, args.out, args.report_only, args.compare_with)
    except (RestoreError, FileNotFoundError, KeyError) as error:
        print(f'restore failed: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    compare_report = report.get('compare')
    if compare_report and (compare_report['attention_differs'] or compare_report['prediction_differs']):
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
