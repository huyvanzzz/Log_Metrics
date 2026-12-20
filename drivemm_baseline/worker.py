"""The GPU worker: load DriveMM, calibrate the batch size (once), then answer every pending question with receipts."""
import argparse
import time
import traceback
from pathlib import Path

from .files import read_json as _read, write_json as _json
from . import store
from .calibrate import calibrate, format_table
from .data import plan_batches
from .monitor import ResourceMonitor, environment, save_stage
from .sources import GENERATION


def _status(output, **values):
    _json(Path(output) / 'status.json', dict(values, heartbeat=time.time()))
    progress = f" {values['done']}/{values['total']}" if 'done' in values else ''
    print(f"[{time.strftime('%H:%M:%S')}] {values['state']}{progress}", flush=True)


def run(config_path):
    import numpy as np
    import torch
    from drivemm_cache.cache import CacheReader
    from .model import generate_batch, load_model
    from .prompt import prepare_tokenizer
    execution = _read(config_path)
    output, drive = Path(execution['output']), Path(execution['drive'])
    try:
        config = store.read_run(drive)
        inputs = _read(drive / 'inputs.json')
        input_ids = {int(k): v for k, v in inputs['input_ids'].items()}
        frame_of = {int(k): v for k, v in config['frame_of'].items()}
        lengths = {e: len(v) for e, v in input_ids.items()}
        sample_ids = config['sample_ids']
        capture_enabled = bool(config['identity'].get('capture'))
        if capture_enabled:
            from .attention import capture, save_batch
        reader = CacheReader(execution['cache_dir'], check=False)  # fully validated by prepare()
        device_name = execution.get('device', 'cuda:0')
        monitor = ResourceMonitor([output], gpu=0 if device_name.startswith('cuda') else None).start()
        env = environment([output])
        _status(output, state='loading')
        with monitor.stage('load_model') as stage:
            model = load_model(execution['model_dir'], device=device_name)
        save_stage(drive, 'load_model', stage, env=env)
        tokenizer = prepare_tokenizer(execution['model_dir'])
        device = next(model.parameters()).device
        cache_frames = {}

        def features(frame):
            if frame not in cache_frames:
                cache_frames.clear()  # one frame at a time
                cache_frames[frame] = torch.from_numpy(np.ascontiguousarray(reader.features[frame])).to(device)
            return cache_frames[frame]

        def decode(sequences):
            return [tokenizer.decode(s, skip_special_tokens=True) for s in sequences]

        def infer(group, images, **options):
            ids = [input_ids[e] for e in group]
            if not capture_enabled:
                return generate_batch(model, ids, images, **options), None
            spans = [inputs['question_spans'][str(e)] for e in group]
            with capture(ids, spans, config['layers']) as results:
                generated = generate_batch(model, ids, images, **options)
            return generated, results

        calibration_path = drive / 'calibration.json'
        calibration = _read(calibration_path) if calibration_path.exists() else None
        if calibration is not None and (calibration.get('fingerprint'), calibration.get('gpu')) != (config['fingerprint'], env.get('gpu')):
            calibration = None  # another model/prompts or another GPU: measure again
        if calibration is None:
            _status(output, state='calibrating')
            longest = sorted(input_ids, key=lambda e: -lengths[e])[:64]
            entries = [dict(eval_id=e, ids=input_ids[e], frame=frame_of[e]) for e in longest]

            def generate(subset, new_tokens):
                return infer([e['eval_id'] for e in subset], [features(e['frame']) for e in subset],
                             max_new_tokens=new_tokens, min_new_tokens=new_tokens)

            report = calibrate(generate, entries, config['calibration_new_tokens'], monitor)
            for trial in report['trials']:
                if trial['passed']:
                    save_stage(drive, f"calibration_b{trial['batch_size']}", dict(
                        torch_allocated_peak=trial['torch_allocated_peak'], torch_reserved_peak=trial['torch_reserved_peak'],
                        gpu_device_used_peak=trial['gpu_device_used_peak'], ram_used_peak=trial['ram_used_peak'],
                        seconds=trial['seconds']))
            calibration = dict(report, fingerprint=config['fingerprint'], gpu=env.get('gpu'))
            _json(calibration_path, calibration)
            print(format_table(report), flush=True)
        batch_size = int(execution['batch_size'] or calibration['selected']['batch_size'])
        done = store.committed(drive, config)
        pending = [e for e in range(len(sample_ids)) if e not in done]
        batches = plan_batches(pending, frame_of, lengths, batch_size)
        total = len(sample_ids)
        progress = dict(total=total, batch_size=batch_size, started=time.time(), resumed=len(done),
                        capture=capture_enabled)
        done_count = len(done)
        _status(output, state='running', done=done_count, **progress)
        with monitor.stage('generation') as stage:
            try:
                for frame, group in batches:
                    (sequences, finished), results = infer(group, [features(frame)] * len(group),
                                                          max_new_tokens=GENERATION['max_new_tokens'])
                    records = [dict(eval_id=e, sample_id=sample_ids[e], prediction=text, new_tokens=len(seq), finished=flag)
                               for e, text, seq, flag in zip(group, decode(sequences), sequences, finished)]
                    if capture_enabled:
                        save_batch(drive, config, records, results)
                        del results
                    store.commit(drive, config, frame, records, batch_size)
                    done_count += len(group)
                    _status(output, state='running', done=done_count, **progress)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(f'CUDA out of memory with batch size {batch_size} (calibration used a fixed worst case). '
                                   'Set BATCH_SIZE to a smaller value and launch again; finished batches are kept.') from exc
        save_stage(drive, 'generation', stage)
        monitor.stop()
        _status(output, state='complete', done=total, **progress)
    except BaseException as exc:
        _status(output, state='error', error=repr(exc), traceback=traceback.format_exc(), log=str(Path(output) / 'worker.log'))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == '__main__':
    main()
