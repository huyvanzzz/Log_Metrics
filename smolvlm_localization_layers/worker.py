"""One stage/shard subprocess. Only inference stages load a model."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from .config import BATCH_SIZE, CAMERA_ORDER, LAYER_GROUPS, METRIC_GROUPS
RANKING_LAYERS = ()
from .runtime import (_library_versions, _pid_path, input_rows, measurement_sources,
                      process_pending, read_run, shard_rows)
from smolvlm_probing.state import atomic_json, load_stage, save_record


from smolvlm_probing.worker import trim_response, decisions_for, _flatten_decisions, _batch, _inference_context


def run_worker(config_path, stage, shard):
    from smolvlm_probing.localization import evaluate_targets
    if stage not in ('preflight','baseline','localization'):
        raise ValueError('Unknown localization-only stage')
    run = read_run(config_path)
    if run['measurement_sources'] != measurement_sources() or run['versions'] != _library_versions():
        raise ValueError('Worker measurement code/library identity differs')
    rows = shard_rows(run, shard)
    ids = [row['sample_id'] for row in rows]
    all_ids = [row['sample_id'] for row in input_rows(run)]
    output = Path(run['output_root'])
    status_path = output / 'logs' / f'{stage}_{shard}.json'
    start = time.monotonic()
    status = dict(status='running', stage='starting', processed=0, total=len(rows), fingerprint=run['identity'][stage])
    def progress(event):
        status.update(event)
        status['elapsed_seconds'] = round(time.monotonic()-start, 2)
        atomic_json(status_path, status)
        print(json.dumps(status, allow_nan=False), flush=True)
    try:
        if stage == 'preflight':
            import torch
            from .preflight import numerical_preflight as native_preflight
            model, reader = _inference_context(run, rows)
            probe = sorted(rows, key=lambda row: len(row['input_ids']))
            selected = [probe[0]] if len(probe) == 1 else [probe[0], probe[-1]]
            receipt = native_preflight(model, _batch(reader, selected, model.processor, 'cuda:0'))
            atomic_json(output / 'logs' / f'preflight_{shard}_receipt.json', dict(receipt,
                fingerprint=run['identity']['baseline'], gpu=torch.cuda.get_device_name(0)))
            progress(dict(status='complete', stage='complete', total=len(selected), processed=len(selected)))
            return
        # Files are shared by shards; load the global allowlist, then select this shard.
        complete = load_stage(output, stage, all_ids, run['identity'][stage])
        completed = set(complete) & set(ids)
        progress(dict(processed=len(completed)))
        if len(completed) == len(rows):
            progress(dict(status='complete', stage='complete'))
            return
        if stage == 'localization':
            baseline = load_stage(output, 'baseline', all_ids, run['identity']['baseline'])
            for row in rows:
                if row['sample_id'] in completed:
                    continue
                base, arrays = baseline[row['sample_id']]
                maps = arrays['target_maps']
                if maps.ndim != 3 or maps.shape[1:] != (2,384):
                    raise ValueError('Target map group count/visual geometry must be [targets,2,384]')
                partitions, cursor = {}, 0
                for partition in ('with_coordinates', 'without_coordinates'):
                    decisions = base['target_decisions'][partition]
                    count = sum(decision['status'] == 'eligible' for decision in decisions)
                    evaluated = evaluate_targets(decisions, maps[cursor:cursor+count], layer_groups=METRIC_GROUPS)
                    local = cursor
                    for target in evaluated:
                        if target['status'] == 'eligible':
                            target['map_index'] = local
                            local += 1
                    partitions[partition] = evaluated
                    cursor += count
                if cursor != len(maps):
                    raise ValueError('Target-map count differs from eligible targets')
                record = dict(sample_id=row['sample_id'], status='complete', partitions=partitions)
                save_record(output, stage, record, run['identity'][stage])
                completed.add(row['sample_id'])
                progress(dict(stage='localization', processed=len(completed)))
        else:
            import torch
            from smolvlm_probing.measurement import collect_baseline
            from smolvlm_attention.generated_runtime import generation_config
            progress(dict(stage='loading_model'))
            model, reader = _inference_context(run, rows)
            progress(dict(stage='native_preflight'))
            probe = sorted(rows, key=lambda row: len(row['input_ids']))
            probe_rows = [probe[0]] if len(probe) == 1 else [probe[0], probe[-1]]
            from .preflight import numerical_preflight as native_preflight
            earlier = output / 'logs' / f'preflight_{shard}_receipt.json'
            receipt = json.loads(earlier.read_text()) if earlier.exists() else None
            if receipt is None or receipt.get('fingerprint') != run['identity']['baseline']:
                receipt = native_preflight(model, _batch(reader, probe_rows, model.processor, 'cuda:0'))
            atomic_json(output / 'logs' / f'{stage}_{shard}_preflight.json', dict(receipt,
                fingerprint=run['identity'][stage], gpu=torch.cuda.get_device_name(0)))
            generation = load_stage(output, 'generation', all_ids, run['identity']['generation'])
            def measure(selected):
                if stage == 'baseline':
                    missing = [row for row in selected if row['sample_id'] not in generation]
                    if missing:
                        batch = _batch(reader, missing, model.processor, 'cuda:0')
                        with torch.inference_mode():
                            generated = model.generate_from_features(input_ids=batch['input_ids'],
                                attention_mask=batch['attention_mask'], visual_features=batch['visual_features'],
                                generation_config=generation_config(model.native, max_new_tokens=64)).cpu().tolist()
                        for row, raw in zip(missing, generated):
                            result = dict(sample_id=row['sample_id'], status='complete',
                                **trim_response(model.processor.tokenizer, raw, model.native.config.image_token_id,
                                    eos_token_id=model.native.generation_config.eos_token_id))
                            save_record(output, 'generation', result, run['identity']['generation'])
                            generation[row['sample_id']] = (result, {})
                    active, decisions, records = [], {}, {}
                    for row in selected:
                        gen = generation[row['sample_id']][0]
                        matches = decisions_for(row, model.processor.tokenizer, gen)
                        decisions[row['sample_id']] = matches
                        record = dict(gen, target_decisions=matches)
                        if gen['generation_status'] == 'valid':
                            active.append(row)
                        else:
                            record.update(score={'mean_logprob': None, 'token_logprobs': [], 'token_count': 0},
                                ranking_layers=list(RANKING_LAYERS), _ranking=np.zeros((0,384), np.float32),
                                _target_maps=np.zeros((0,2,384), np.float32))
                        records[row['sample_id']] = record
                    if active:
                        generated_ids = [generation[row['sample_id']][0]['generated_ids'] for row in active]
                        target_queries = [[decision['token_indices'] for decision in _flatten_decisions(decisions[row['sample_id']])
                            if decision['status'] == 'eligible'] for row in active]
                        measured = collect_baseline(model, _batch(reader, active, model.processor, 'cuda:0'),
                            generated_ids, target_queries=target_queries, ranking_layers=(), layer_groups=LAYER_GROUPS)
                        for i, row in enumerate(active):
                            records[row['sample_id']].update(score=measured['scores'][i],
                                ranking_layers=measured['ranking_layers'], _ranking=measured['ranking'][i].numpy(),
                                _target_maps=measured['target_maps'][i].numpy())
                    return [records[row['sample_id']] for row in selected]
            def save(record):
                arrays = {key[1:]: record.pop(key) for key in list(record) if key.startswith('_')}
                save_record(output, stage, record, run['identity'][stage], **arrays)
            progress(dict(stage='measuring', batch_size=BATCH_SIZE,
                          conditions_per_question=1))
            final_size = process_pending(rows, completed, measure, save, batch_size=BATCH_SIZE, progress=progress)
            progress(dict(final_batch_size=final_size, peak_vram_bytes=torch.cuda.max_memory_reserved(0)))
        verified = load_stage(output, stage, all_ids, run['identity'][stage])
        if not set(ids) <= set(verified):
            raise ValueError('Shard coverage incomplete')
        progress(dict(status='complete', stage='complete', processed=len(rows)))
    except Exception as exc:
        progress(dict(status='failed', stage='failed', error=repr(exc)))
        raise


def main():
    from filelock import FileLock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', required=True, choices=('preflight', 'baseline', 'localization'))
    parser.add_argument('--shard', required=True, type=int)
    args = parser.parse_args()
    run = read_run(args.config)
    logs = Path(run['output_root']) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    pid_path = _pid_path(run, args.stage, args.shard)
    try:
        with FileLock(str(logs / f'shard_{args.shard}.lock'), timeout=0):
            run_worker(args.config, args.stage, args.shard)
    finally:
        if pid_path.exists() and json.loads(pid_path.read_text())['pid'] == os.getpid():
            pid_path.unlink()


if __name__ == '__main__':
    main()
