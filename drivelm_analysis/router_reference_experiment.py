"""Generate reference answers, score them, and compare matched-budget oracles."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_router.config import K_VALUES
from internvl_topk_benchmark.config import GENERATION
import router_kaggle as router


def choose_oracle(delta, desired_mean_k):
    """Search empirical threshold breakpoints for the closest attainable mean K."""
    budgets = np.asarray(K_VALUES)
    if (delta.ndim != 2 or delta.shape[1] != len(budgets) or not len(delta)
            or not np.isfinite(delta).all() or not budgets[0] <= desired_mean_k <= budgets[-1]):
        raise ValueError('Oracle requires finite [QA, K] deltas and a valid mean token budget')
    cutoffs = np.unique(np.clip(delta, 0, -np.log(np.finfo(float).tiny)))

    def at(cutoff):
        eligible = delta <= cutoff
        index = np.where(eligible.any(axis=1), eligible.argmax(axis=1), len(budgets) - 1)
        return index, eligible.any(axis=1)

    low, high = 0, len(cutoffs)
    while low < high:
        mid = (low + high) // 2
        if budgets[at(cutoffs[mid])[0]].mean() > desired_mean_k:
            low = mid + 1
        else:
            high = mid
    candidates = cutoffs[np.unique(np.clip([low - 1, low], 0, len(cutoffs) - 1))]
    best = None
    for proposed in candidates:
        tau = float(np.exp(-proposed))
        cutoff = -np.log(tau)
        while cutoff < proposed:
            tau = float(np.nextafter(tau, 0))
            cutoff = -np.log(tau)
        indices, passed = at(cutoff)
        selected = budgets[indices]
        mean = float(selected.mean())
        key = (abs(mean - desired_mean_k), mean)
        if best is None or key < best[0]:
            ratio = np.exp(-np.maximum(delta[np.arange(len(delta)), indices], 0))
            best = (key, selected, dict(tau=tau, mean_k=mean, fallback_count=int((~passed).sum()),
                                        mean_confidence_ratio=float(ratio.mean()),
                                        histogram={str(k): int((selected == k).sum()) for k in budgets}))
    return best[1:]


def oracle_sweep(delta):
    budgets = np.asarray(K_VALUES)
    summary = []
    for tick in range(900, 1001, 5):
        tau = tick / 1000
        passed = delta <= -np.log(tau)
        any_passed = passed.any(axis=1)
        indices = np.where(any_passed, passed.argmax(axis=1), len(budgets) - 1)
        summary.append(dict(tau=tau, mean_k=float(budgets[indices].mean()),
                            fallback_count=int((~any_passed).sum())))
    return summary


def _run_shards(kind, output, rows, devices, request):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / 'stage.lock')):
        shards = router.partition_frames(rows, len(devices))
        request = dict(request, kind=kind, shards=shards, root=str(output), rows=identity(rows),
                       code=dict(experiment=digest(__file__), nll=digest(router.__file__)))
        plan = output / 'plan.json'
        if plan.exists() and read_json(plan) != request:
            raise ValueError(f'Inputs changed for {output}. Use a new experiment output directory.')
        atomic_json(plan, request)
        atomic_jsonl(output / 'rows.jsonl', rows)
        parts = [output / f'rank_{i}' for i in range(len(shards))]
        jobs = []
        for i, (ids, part) in enumerate(zip(shards, parts, strict=True)):
            name = 'router_nll.jsonl' if kind == 'generation_nll' else 'predictions.jsonl'
            complete = part / 'experiment_complete.json'
            done = 0
            if complete.is_file():
                expected = dict(count=len(ids), sha256=digest(part / name))
                if read_json(complete) != expected:
                    raise ValueError(f'Completed GPU shard differs from its receipt: {part}')
                done = len(ids)
            jobs.append((['-m', 'router_reference_experiment', str(plan), str(i)],
                         output / f'rank_{i}.status.json', output / f'rank_{i}.log', len(ids), done))
        router.launch_workers(jobs, devices, kind)
    return parts, shards


def run_generation(output, rows, receipt, base, merged, target_dir, devices, *, batch_size, ks=None):
    output = Path(output)
    request = dict(receipt=receipt, base=str(base), merged=str(merged), target=str(target_dir),
                   target_sha=read_json(Path(target_dir) / 'manifest.json')['targets_sha256'],
                   model=read_json(Path(merged) / 'manifest.json')['identity'],
                   generation=GENERATION, batch_size=batch_size,
                   ks=None if ks is None else [int(k) for k in ks])
    parts, shards = _run_shards('full_generation' if ks is None else 'oracle_generation', output, rows, devices, request)
    records = [None] * len(rows)
    for part, indices in zip(parts, shards, strict=True):
        for index, row in zip(indices, read_jsonl(part / 'predictions.jsonl'), strict=True):
            if row['sample_id'] != rows[index]['sample_id'] or row['eval_id'] != index:
                raise ValueError('Generation shard QA mapping differs')
            records[index] = row
    if any(row is None for row in records):
        raise ValueError('Generation output does not cover all QA')
    return atomic_jsonl(output / 'predictions.jsonl', records)


def generation_nll(output, rows, source, receipt, base, merged, target_dir, devices, *, references, options, policy):
    output = Path(output)
    request = dict(receipt=receipt, base=str(base), merged=str(merged), target=str(target_dir),
                   target_sha=policy['targets_sha256'], references=str(references), options=options,
                   policy=dict(policy, references_sha256=digest(references), reference_source='full_generation'),
                   model=policy['model'])
    parts, shards = _run_shards('generation_nll', output / 'workers', rows, devices, request)
    raw = router.finish_nll(output / 'nll', parts, shards, rows, request['policy'], options)
    table = router.export_train_nll(raw, rows, source)
    atomic_json(table.with_name('export.json'), dict(sha256=hashlib.sha256(table.read_bytes()).hexdigest()))
    return table


def _generation_worker(model, prepared, tokenizer, reader, rows, indices, request, root, progress):
    from internvl_router.selection import plan_batches
    from internvl_sum24.benchmark import generate_batch
    from internvl_sum24.data import topk_indices

    if request['ks'] is None:
        plan = [list(range(start, min(start + request['batch_size'], len(rows))))
                for start in range(0, len(rows), request['batch_size'])]
        selections = None
    else:
        ks = [request['ks'][i] for i in indices]
        plan = plan_batches(ks, [len(row['input_ids']) for row in prepared], request['batch_size'])
        target = np.load(Path(request['target']) / 'targets.npy', mmap_mode='r', allow_pickle=False)
        selections = {}
        for k in K_VALUES:
            members = [i for i, chosen in enumerate(ks) if chosen == k]
            if members:
                for i, selection in zip(members, topk_indices(target[[indices[i] for i in members]], k), strict=True):
                    selections[i] = selection.tolist()

    records = [None] * len(rows)
    done = 0
    for number, members in enumerate(plan):
        journal = root / 'batches' / f'{number:06d}.json'
        if journal.exists():
            saved = read_json(journal)
            if saved['sha256'] != identity(saved['rows']):
                raise ValueError('Generation batch checksum differs')
            values = saved['rows']
        else:
            batch = [prepared[i] if selections is None else dict(prepared[i], selection=selections[i]) for i in members]
            feats = router.features_for(members, rows, reader)
            generated = generate_batch(model, tokenizer, batch, feats, name='base' if selections is None else 'top_k')
            values = [dict(value, sample_id=rows[i]['sample_id'], eval_id=indices[i],
                           reference=rows[i]['answer'], k=router.TOKENS if selections is None else ks[i])
                      for i, value in zip(members, generated, strict=True)]
            atomic_json(journal, dict(rows=values, sha256=identity(values)))
        for i, value in zip(members, values, strict=True):
            if value['sample_id'] != rows[i]['sample_id'] or value['eval_id'] != indices[i]:
                raise ValueError('Generation batch QA mapping differs')
            records[i] = value
        done += len(members)
        progress(done)
    atomic_jsonl(root / 'predictions.jsonl', records)


def attach_generated_tokens(prepared, references, eos):
    """Preserve exact generated IDs and match the GT policy of excluding terminal EOS."""
    result = []
    for row, reference in zip(prepared, references, strict=True):
        tokens = reference['generated_ids']
        if tokens and tokens[-1] == eos:
            tokens = tokens[:-1]
        tokens = tokens or [eos]
        ids = np.concatenate((row['input_ids'], np.asarray(tokens, dtype=np.int32)))
        if len(ids) > 4096:
            raise ValueError('Generated reference exceeds the NLL context limit')
        result.append(dict(row, input_ids=ids, answer_len=len(tokens)))
    return result


def worker(plan, rank):
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import open_cache
    from transformers import AutoTokenizer

    request = read_json(plan)
    stage = Path(request['root'])
    root = stage / f'rank_{rank}'
    rows = read_jsonl(stage / 'rows.jsonl')
    if identity(rows) != request['rows']:
        raise ValueError('Workload identity differs')
    indices = request['shards'][rank]
    rows = [rows[i] for i in indices]
    status = stage / f'rank_{rank}.status.json'

    def progress(done, phase='measuring'):
        atomic_json(status, dict(done=done, phase=phase))

    with FileLock(str(root) + '.worker.lock'):
        progress(0, 'loading model and tokenizing')
        if read_json(Path(request['merged']) / 'manifest.json')['identity'] != request['model']:
            raise ValueError('Merged model differs from the experiment plan')
        reader = open_cache(request['receipt'])
        model = load_merged(request['merged'], 'cuda:0').eval()
        model.model.config.output_hidden_states = False
        prepared = router.encode(rows, request['base'])
        if request['kind'] == 'generation_nll':
            policy = request['policy']
            if digest(request['references']) != policy['references_sha256']:
                raise ValueError('Full-generation answers changed')
            all_refs = read_jsonl(request['references'])
            refs = [all_refs[i] for i in indices]
            if any(row['sample_id'] != ref['sample_id'] for row, ref in zip(rows, refs, strict=True)):
                raise ValueError('Generated answer does not match its training QA')
            prepared = attach_generated_tokens(prepared, refs, GENERATION['eos_token_id'])
            target = np.load(Path(request['target']) / 'targets.npy', mmap_mode='r', allow_pickle=False)
            artifact = router.run_nll(model, rows, prepared, reader, target[indices], root,
                                      router.shard_policy(policy, indices), on_progress=progress, **request['options'])
        else:
            tokenizer = AutoTokenizer.from_pretrained(request['base'], trust_remote_code=True, use_fast=False,
                                                      local_files_only=True)
            _generation_worker(model, prepared, tokenizer, reader, rows, indices, request, root, progress)
            artifact = root / 'predictions.jsonl'
        atomic_json(root / 'experiment_complete.json', dict(count=len(rows), sha256=digest(artifact)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    parser.add_argument('rank', type=int)
    args = parser.parse_args()
    worker(args.plan, args.rank)
