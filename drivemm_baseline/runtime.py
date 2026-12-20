"""Notebook-facing steps: fetch -> prepare -> launch -> wait -> score -> report. Rerunning any step resumes."""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .files import read_json as _read, write_json as _json
from . import store
from .calibrate import format_table
from .data import download_cache, frame_rows, load_cache, read_rows, run_identity, tokenize_prompts
from .model import download_model, verify_model
from .monitor import ResourceMonitor, environment, save_stage
from .prompt import prepare_tokenizer
from .sources import GENERATION, MODEL_REVISION, PREPARED_SHA256, TEST_FRAMES, resolve_prepared

_PROCESSES = {}
GiB = 1024 ** 3


@contextmanager
def monitored(output, drive, name):
    """Peak RAM/disk of a notebook-side step (downloads, validation), recorded in resources.json."""
    monitor = ResourceMonitor([output]).start()
    try:
        with monitor.stage(name) as stage:
            yield stage
    finally:
        monitor.stop()
        save_stage(drive, name, stage, env=environment([output]))


def fetch_cache(output, drive, handle):
    directory = Path(output) / 'cache'
    with monitored(output, drive, 'download_cache'):
        download_cache(handle, directory)
    return directory


def fetch_model(output, drive):
    directory = Path(output) / 'model'
    with monitored(output, drive, 'download_model'):
        download_model(directory)
    with monitored(output, drive, 'verify_model'):
        verify_model(directory)
    return directory


def prepare(output, drive, *, cache_dir, model_dir, prepared_input='', batch_size=None, attention=False):
    """Validate the cache, tokenize the prompts and create/reopen the run. Returns the execution config path."""
    output, drive = Path(output).resolve(), Path(drive)
    if (drive / 'run.json').exists() and bool(store.read_run(drive)['identity'].get('capture')) != attention:
        raise ValueError('Select a separate DRIVE_RUN for attention and baseline')
    output.mkdir(parents=True, exist_ok=True)
    prepared = resolve_prepared(prepared_input)
    rows = read_rows(prepared)
    with monitored(output, drive, 'validate_cache'):
        reader = load_cache(cache_dir)
    manifest = reader.manifest
    if manifest['model']['revision'] != MODEL_REVISION or manifest['shape'] != [TEST_FRAMES, 6, 729, 4096]:
        raise ValueError('The cache was not built from this checkpoint revision / geometry')
    if manifest['sources']['prepared_sha256'] != PREPARED_SHA256:
        raise ValueError('The cache was built for another test.jsonl')
    try:
        frame_of = frame_rows(rows, reader)
    except KeyError as exc:
        raise ValueError('A question refers to a frame that is not in the cache') from exc
    with monitored(output, drive, 'tokenize'):
        tokenizer = prepare_tokenizer(model_dir)
        ids, inputs_identity = tokenize_prompts(rows, model_dir, drive / 'inputs.json', tokenizer,
                                                **({'attention': True} if attention else {}))
        answer_tokens = max(len(tokenizer(r['answer'], add_special_tokens=False)['input_ids']) for r in rows)
    identity = run_identity(rows, manifest, inputs_identity, GENERATION)
    if attention:
        identity['capture'] = 'prefill-last-mvpruner-mean-fp16-v1'
    config = store.init_run(drive, identity,
                            **({'layers': _read(Path(model_dir) / 'config.json')['num_hidden_layers']} if attention else {}),
                            frame_of={str(k): v for k, v in frame_of.items()}, sample_ids=[r['sample_id'] for r in rows],
                            calibration_new_tokens=max(1, min(answer_tokens, GENERATION['max_new_tokens'])))
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError('BATCH_SIZE must be a positive integer or None (auto)')
    path = output / 'execution.json'
    _json(path, dict(output=str(output), drive=str(drive), cache_dir=str(Path(cache_dir).resolve()),
                     model_dir=str(Path(model_dir).resolve()), prepared_file=str(prepared), batch_size=batch_size,
                     device='cuda:0'))
    done = len(store.committed(drive, config))
    print(f'{len(rows)} questions, {done} already answered. Longest answer: {answer_tokens} tokens '
          f"(calibration generates {config['calibration_new_tokens']}).")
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


def launch(config_path):
    execution = _read(config_path)
    output = Path(execution['output'])
    record = output / 'cache_worker0.json'
    if record.exists() and _alive(_read(record)['pid']):
        raise RuntimeError('The worker is still running; rerun the wait cell instead.')
    (output / 'status.json').unlink(missing_ok=True)
    with (output / 'worker.log').open('ab') as log:
        process = subprocess.Popen([sys.executable, '-m', 'drivemm_baseline.worker', '--config', str(config_path)],
                                   stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parent.parent))
    _PROCESSES[process.pid] = process
    _json(record, dict(pid=process.pid, log=str(output / 'worker.log')))
    return process.pid


def wait(config_path, poll=5.0):
    """Progress until the worker finishes. Rerun after an interruption of this cell (the worker keeps running)."""
    from tqdm.auto import tqdm
    execution = _read(config_path)
    output, drive = Path(execution['output']), Path(execution['drive'])
    total = len(_read(drive / 'run.json')['sample_ids'])
    bar = tqdm(total=total, desc='Questions', unit='question')
    shown = False
    try:
        while True:
            status = _read(output / 'status.json') if (output / 'status.json').exists() else {}
            if not shown and (drive / 'calibration.json').exists():
                bar.write(format_table(_read(drive / 'calibration.json')))
                shown = True
            bar.update(status.get('done', 0) - bar.n)
            bar.set_postfix(state=status.get('state', 'starting'), batch=status.get('batch_size'))
            if status.get('state') == 'error':
                raise RuntimeError(f"Worker failed: {status['error']} (log: {status['log']})")
            if status.get('state') == 'complete':
                return status
            record = output / 'cache_worker0.json'
            if record.exists() and not _alive(_read(record)['pid']) and status.get('state') != 'complete':
                raise RuntimeError('The worker exited without finishing; see worker.log, then launch again to resume.')
            time.sleep(poll)
    finally:
        bar.close()


def score(config_path):
    """Score every prediction with the repository's scorer (BLEU-1..4, METEOR, ROUGE-L, CIDEr). Needs Java."""
    from internvl_benchmark.scoring import score_rows
    execution = _read(config_path)
    drive = Path(execution['drive'])
    config = store.read_run(drive)
    done = store.committed(drive, config)
    rows = read_rows(execution['prepared_file'], expected=len(config['sample_ids']))
    if len(done) != len(rows):
        raise ValueError(f'{len(rows) - len(done)} questions are not answered yet')
    scored = [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], reference=r['answer'], prediction=done[r['eval_id']]['prediction'])
              for r in rows]
    result = score_rows(scored, expected_count=len(rows))
    records = [done[e] for e in range(len(rows))]
    result['generation'] = dict(unfinished_at_1024_tokens=sum(not r['finished'] for r in records),
                                mean_new_tokens=sum(r['new_tokens'] for r in records) / len(records),
                                max_new_tokens=max(r['new_tokens'] for r in records),
                                batch_sizes=dict(Counter(r['batch_size'] for r in records)))
    with (drive / 'predictions.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for row in scored:
            if config['identity'].get('capture'):
                row = dict(row, question=rows[row['eval_id']]['question'])
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    _json(drive / 'metrics.json', result)
    print(json.dumps(result['metrics_display'], indent=1))
    return result


def report(config_path):
    """Print peak VRAM / RAM / disk per stage and what they mean for a 24 GB / low-RAM machine."""
    execution = _read(config_path)
    drive = Path(execution['drive'])
    data = _read(drive / 'resources.json')
    env = data.get('environment', {})
    calibration = _read(drive / 'calibration.json') if (drive / 'calibration.json').exists() else None
    lines = [f"GPU {env.get('gpu')} ({env.get('gpu_vram_total', 0) / GiB:.1f} GiB) | system RAM {env.get('ram_total', 0) / GiB:.1f} GiB"
             f" | torch {env.get('torch')} transformers {env.get('transformers')} | Python {env.get('python')}",
             'stage                     seconds   RAM peak (RSS)  RAM used peak  GPU device peak  torch alloc peak  disk used peak']
    for name, s in data['stages'].items():
        disk = max(s.get('disk_used_peak', {0: 0}).values(), default=0)
        lines.append(f"{name:<24} {s.get('seconds', 0):>8.0f}  {s.get('rss_peak', 0) / GiB:>11.2f} GiB  {s.get('ram_used_peak', 0) / GiB:>9.2f} GiB"
                     f"  {s.get('gpu_device_used_peak', 0) / GiB:>11.2f} GiB  {s.get('torch_allocated_peak', 0) / GiB:>12.2f} GiB  {disk / GiB:>9.2f} GiB")
    one = next((t for t in (calibration or {}).get('trials', []) if t['batch_size'] == 1 and t.get('passed')), None)
    if one:
        lines.append(f"Batch 1, worst-case prompt, {calibration['new_tokens']} new tokens: GPU device {one['gpu_device_used_peak'] / GiB:.2f} GiB "
                     f"(torch allocated {one['torch_allocated_peak'] / GiB:.2f}, reserved {one['torch_reserved_peak'] / GiB:.2f}).")
    print('\n'.join(lines))
    return data
