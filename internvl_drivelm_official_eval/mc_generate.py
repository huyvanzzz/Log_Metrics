"""Generate answers for the official-format multiple-choice questions (full 1536 visual tokens).

Prompt = repo-native InternVL2.5 six-camera template (internvl_benchmark.inputs.render_prompt) around
the official question text verbatim. Generation = natural EOS, greedy, max 512 new tokens
(internvl_drivelm_val.worker.generate_val_batch); no reference-length quota.
"""
import json
from pathlib import Path

import numpy as np

from .config import ADAPTER_REPO, ADAPTER_REVISION, PILOT_LIMIT

IMAGE_TOKEN_ID = 92546
VISUAL_TOKENS = 1536
LETTERS = ('A', 'B', 'C', 'D')


def select_pilot(mc_questions, limit=PILOT_LIMIT, *, seed=0):
    """Seeded, balanced between moving_status and behavior; original order kept."""
    kinds = sorted({m['kind'] for m in mc_questions})
    rng = np.random.Generator(np.random.PCG64(seed))
    chosen = set()
    for j, kind in enumerate(kinds):
        idx = [i for i, m in enumerate(mc_questions) if m['kind'] == kind]
        take = min(len(idx), limit // len(kinds) + (1 if j < limit % len(kinds) else 0))
        chosen.update(int(i) for i in rng.choice(idx, size=take, replace=False))
    return [m for i, m in enumerate(mc_questions) if i in chosen]


def prepare_mc_rows(mc_rows, tokenizer, render, cache_index, *, frame_key):
    rows = []
    for m in mc_rows:
        ids = list(map(int, tokenizer(render(m['question']), add_special_tokens=True, truncation=False)['input_ids']))
        positions = [j for j, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
        if len(positions) != VISUAL_TOKENS or positions[-1] == len(ids) - 1:
            raise ValueError(f'{m["official_id"]}: native prompt must contain {VISUAL_TOKENS} image tokens before the text')
        key = frame_key(m['camera_paths'])
        if key not in cache_index:
            raise ValueError(f'{m["official_id"]}: frame missing from projected cache')
        rows.append(dict(m, id=m['official_id'], raw_question=m['question'], input_ids=ids,
                         image_positions=positions, feature_index=int(cache_index[key])))
    return rows


def pilot_summary(predictions, mc_questions):
    """Exact-letter rate and official accuracy (answer == GT, no normalisation) per kind."""
    gt = {m['official_id']: m for m in mc_questions}
    def empty():
        return dict(count=0, exact_letter=0, correct=0)
    total, by_kind = empty(), {}
    for p in predictions:
        m = gt[p['official_id']]
        for bucket in (total, by_kind.setdefault(m['kind'], empty())):
            bucket['count'] += 1
            bucket['exact_letter'] += int(p['answer'] in LETTERS)
            bucket['correct'] += int(p['answer'] == m['answer'])
    return dict(total, by_kind=by_kind)


def check_adapter_commit(artifact, repo, commit):
    """A merged model is usable only if it was merged from exactly this adapter repo and commit."""
    adapter = (artifact.get('identity') or {}).get('adapter') or {}
    if adapter.get('repo') != repo or adapter.get('revision') != commit:
        raise ValueError(f'Merged model adapter {adapter.get("repo")}@{adapter.get("revision")} '
                         f'is not the requested adapter {repo}@{commit}')


def resolve_model(adapter_repo, adapter_revision, merged_model_input='', base_input=''):
    """Resolve the adapter revision (e.g. 'main') to a commit, then return a verified merged model for it.

    Unlike internvl_drivelm_val.runtime._resolve_merged_model this never silently reuses whichever merged
    model is lying in /kaggle/input: a model is used only if its manifest names this exact commit.
    """
    from huggingface_hub import HfApi
    from internvl_analysis.checkpoint import prepare_model, verify_artifact
    from internvl_drivelm_val.runtime import _find_complete_merged_artifact, _resolve_base_model_dir
    commit = HfApi().model_info(adapter_repo, revision=adapter_revision).sha
    if not isinstance(commit, str) or len(commit) != 40:
        raise ValueError('Adapter revision did not resolve to a commit')
    if merged_model_input:
        found = _find_complete_merged_artifact(Path(merged_model_input))
        if found is None:
            raise FileNotFoundError(f'No complete merged model under {merged_model_input}')
        artifact = verify_artifact(found)
        check_adapter_commit(artifact, adapter_repo, commit)
        return artifact, commit
    artifact = prepare_model(_resolve_base_model_dir(base_input), adapter_repo, commit,
                             f'/tmp/internvl_merged_{commit[:12]}')
    check_adapter_commit(artifact, adapter_repo, commit)
    return artifact, commit


def run(mc_questions_path, output_dir, *, limit=None, batch_size=4, merged_model_input='', base_input='',
        projected_cache_input='', adapter_repo=ADAPTER_REPO, adapter_revision=ADAPTER_REVISION):
    import torch
    from transformers import AutoTokenizer
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.checkpoint import load_merged
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import frame_key
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    from internvl_drivelm_val.worker import generate_val_batch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mc = [json.loads(l) for l in Path(mc_questions_path).read_text(encoding='utf-8').splitlines() if l.strip()]
    selected = select_pilot(mc, limit) if limit else mc
    artifact, adapter_commit = resolve_model(adapter_repo, adapter_revision, merged_model_input, base_input)
    model_dir = artifact['path']
    receipt = validate_analysis_cache(find_cache(projected_cache_input), model_identity=artifact['identity']['base'])
    projected = np.load(Path(receipt['path']) / 'projected.npy', mmap_mode='r')
    if projected.shape[0] != len(receipt['index']):
        raise ValueError('Projected cache size does not match its index')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    factory = conversation_factory(model_dir)
    rows = prepare_mc_rows(selected, tokenizer, lambda q: render_prompt(q, factory), receipt['index'], frame_key=frame_key)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_merged(model_dir, 'cuda:0').eval()
    records = []
    from tqdm.auto import tqdm
    for start in tqdm(range(0, len(rows), batch_size), desc='MC generation', unit='batch'):
        batch = rows[start:start + batch_size]
        generated = generate_val_batch(model, tokenizer, batch, [projected[r['feature_index']] for r in batch], topk=False)
        for r, g in zip(batch, generated):
            records.append(dict(official_id=r['official_id'], eval_id=r['eval_id'], kind=r['kind'],
                                question=r['question'], answer=g['prediction'], gt_answer=r['answer'],
                                generated_length=g['generated_length'], stop_reason=g['stop_reason']))
    name = 'mc_pilot_predictions.jsonl' if limit else 'mc_predictions.jsonl'
    (out / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    summary = dict(pilot_summary(records, selected), limit=limit, model_dir=str(model_dir), cache=str(receipt['path']),
                   adapter=f'{adapter_repo}@{adapter_commit}',
                   generation='natural EOS, greedy, max_new_tokens=512 (internvl_topk_benchmark.config.GENERATION)')
    (out / (name.replace('.jsonl', '_summary.json'))).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return records, summary


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Generate answers for official-format multiple-choice questions.')
    parser.add_argument('--mc-questions', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=None, help=f'pilot size, e.g. {PILOT_LIMIT}; omit for all')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--merged-model-input', default='')
    parser.add_argument('--base-input', default='')
    parser.add_argument('--projected-cache-input', default='')
    parser.add_argument('--adapter-repo', default=ADAPTER_REPO)
    parser.add_argument('--adapter-revision', default=ADAPTER_REVISION)
    args = parser.parse_args(argv)
    records, summary = run(args.mc_questions, args.output, limit=args.limit, batch_size=args.batch_size,
                           merged_model_input=args.merged_model_input, base_input=args.base_input,
                           projected_cache_input=args.projected_cache_input,
                           adapter_repo=args.adapter_repo, adapter_revision=args.adapter_revision)
    print(json.dumps({k: v for k, v in summary.items() if k != 'model_dir'}, indent=2))
    for r in records[:10]:
        print(repr(r['answer']), '| GT', r['gt_answer'], '|', r['kind'])


if __name__ == '__main__':
    main()
