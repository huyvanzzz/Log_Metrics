"""Train a text rater on key-masking labels and evaluate in the pruning pass."""

from collections import Counter
from functools import partial
import json
import math
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from smolvlm_attention.data import _json_write
from smolvlm_attention.posprune_ablation.predictor import load_after2_predictor, score_query_union
from smolvlm_inference.cache import digest, records
from .data import Stage, load_test, select
from .downstream import PRUNE_LAYER, _variant, summarize_variants
from .evaluation import write_csv
from .reference import mask_key


class TextRater(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, hidden),
                                     nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, question, final):
        return self.network(torch.cat((question, final.expand_as(question)), dim=-1)).squeeze(-1)


@torch.no_grad()
def training_example(runtime, row, ablation_batch):
    example = runtime.prepare(row, with_answer=True)
    captured = []

    def capture(_layer, _args, output):
        hidden = output[0][0]
        captured.append((hidden[example.question].cpu(), hidden[example.prompt_length - 1].cpu()))

    handle = runtime.text.layers[PRUNE_LAYER - 1].register_forward_hook(capture)
    try:
        baseline = runtime.loss(example)[0]
    finally:
        handle.remove()
    losses = torch.cat([mask_key(runtime, example, positions)
                        for positions in example.question.split(ablation_batch)])
    gain = (losses - baseline).clamp_min(0).cpu()
    if not torch.isfinite(gain).all():
        raise ValueError(f"Nonfinite key-masking reference for sample {row['sample_id']}.")
    question, final = captured[0]
    return dict(question=question, final=final, gain=gain)


def _dataset(runtime, rows, directory, ablation_batch):
    data = []
    directory.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(tqdm(rows, desc=directory.name)):
        path = directory / f'{index}.pt'
        if not path.is_file():
            temporary = path.with_suffix('.tmp')
            torch.save(training_example(runtime, row, ablation_batch), temporary)
            temporary.replace(path)
        item = torch.load(path, map_location='cpu', weights_only=True)
        if item['gain'].sum() > 0:
            data.append(item)
    if not data:
        raise ValueError(f'No questions with positive ablation gain in {directory.name}.')
    return data


def _batches(items, order, size, device):
    for indices in order.split(size):
        batch = [items[i] for i in indices.tolist()]
        question = pad_sequence([item['question'] for item in batch], batch_first=True).to(device)
        final = torch.stack([item['final'] for item in batch])[:, None].to(device)
        gain = pad_sequence([item['gain'] for item in batch], batch_first=True).to(device)
        lengths = torch.tensor([len(item['gain']) for item in batch], device=device)
        valid = torch.arange(question.shape[1], device=device)[None] < lengths[:, None]
        yield question, final, gain / gain.sum(1, keepdim=True), valid


def _fit(model, data, order, size, device, optimizer=None):
    losses, coverage = [], []
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for question, final, target, valid in _batches(data, order, size, device):
            logits = model(question, final).masked_fill(~valid, torch.finfo(question.dtype).min)
            losses_by_row = -(logits.log_softmax(-1) * target).sum(-1)
            if optimizer is not None:
                optimizer.zero_grad()
                losses_by_row.mean().backward()
                optimizer.step()
            losses.extend(losses_by_row.detach().tolist())
            if optimizer is None:
                ranked = target.gather(1, logits.argsort(descending=True, stable=True))
                coverage.extend(ranked[:, :4].sum(-1).tolist())
    return mean(losses), {'4': mean(coverage)} if coverage else {}


def train_text_rater(runtime, prepared, directory, *, train_size, val_size, seed=42,
                    ablation_batch=8, batch_size=32, epochs=12, hidden=128):
    if any(type(n) is not int or n < 1 for n in (train_size, val_size, ablation_batch, batch_size, epochs, hidden)):
        raise ValueError('Training sizes, batch sizes, hidden dimension and epochs must be positive integers.')
    directory, prepared = Path(directory), Path(prepared)
    directory.mkdir(parents=True, exist_ok=True)
    train_path, val_path = prepared / 'train.jsonl', prepared / 'val.jsonl'
    manifest = dict(runtime=runtime.identity, execution=runtime.execution, block=PRUNE_LAYER, seed=seed,
                    train_sha256=digest(train_path), val_sha256=digest(val_path),
                    train_size=train_size, val_size=val_size, ablation_batch=ablation_batch,
                    batch_size=batch_size, epochs=epochs, hidden=hidden)
    path = directory / 'manifest.json'
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError('Training settings changed. Choose a new training output directory.')
    else:
        _json_write(path, manifest)
    train_rows = select(list(records(train_path)), train_size, seed, stratified=False)
    val_rows = select(list(records(val_path)), val_size, seed+1, stratified=False, exclude=train_rows)
    train = _dataset(runtime, train_rows, directory / 'train_features', ablation_batch)
    val = _dataset(runtime, val_rows, directory / 'val_features', ablation_batch)

    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    width = runtime.text.config.hidden_size
    model = TextRater(width, hidden).to(runtime.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best, history = math.inf, []
    checkpoint = directory / 'text_rater.pt'
    for epoch in range(1, epochs+1):
        train_loss, _ = _fit(model, train, torch.randperm(len(train), generator=rng),
                             batch_size, runtime.device, optimizer)
        val_loss, coverage = _fit(model, val, torch.arange(len(val)), batch_size, runtime.device)
        entry = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, validation_coverage=coverage)
        history.append(entry)
        print(entry, flush=True)
        if val_loss < best:
            best = val_loss
            temporary = checkpoint.with_suffix('.tmp')
            torch.save(dict(format='block3_text_rater_v1', runtime=runtime.identity, width=width, hidden=hidden,
                            epoch=epoch, state=model.state_dict()), temporary)
            temporary.replace(checkpoint)
    _json_write(directory / 'training.json', dict(train_questions=len(train), val_questions=len(val), epochs=history))
    return checkpoint


@torch.inference_mode()
def _measure(runtime, row, predictor, rater, budgets, visual_counts, max_new_tokens):
    example = runtime.prepare(row, with_answer=False)
    inputs = dict(input_ids=example.ids, attention_mask=torch.ones_like(example.ids),
                  visual_features=example.features)
    generation = dict(max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
    expected = row['answer']
    score_union = partial(score_query_union, predictor)
    results = []
    for keep in visual_counts:
        baseline = _variant(runtime, inputs, generation, expected, keep=keep,
                            method='predictor_topk', predictor=predictor)
        results.append(dict(variant='final_query_mlp', keep=keep, scoring_ms=0.0,
                            generation_plus_scoring_ms=baseline['latency_ms'], agreement_with_final_query=True,
                            **baseline))
        for k in budgets:
            effective = min(len(example.tokens), k)
            indices = []

            def choose(hidden, last):
                scores = rater(hidden[:, example.question], hidden[:, last])
                selected = example.question[scores.argsort(descending=True, stable=True)[0, :effective]]
                positions = torch.cat((selected, last))[None]
                indices.append(positions)
                return positions

            result = _variant(runtime, inputs, generation, expected, keep=keep, method='predictor_topk',
                              predictor=score_union, predictor_queries=choose)
            results.append(dict(variant=f'learned_top{k}_plus_final_query_mlp', keep=keep, text_raters=effective,
                                mlp_query_positions=indices[0][0].tolist(), scoring_ms=0.0,
                                generation_plus_scoring_ms=result['latency_ms'],
                                agreement_with_final_query=result['prediction'] == baseline['prediction'], **result))
    return dict(variants=results)


def evaluate_text_rater(runtime, prepared, directory, *, predictor_checkpoint, rater_checkpoint,
                        sample_fraction=.5, sample_size=None, seed=43, budgets=(4,),
                        visual_counts=(16, 32), max_new_tokens=128):
    if (not budgets or len(set(budgets)) != len(budgets) or not visual_counts
            or len(set(visual_counts)) != len(visual_counts)
            or any(type(n) is not int or n < 1 for n in (*budgets, *visual_counts, max_new_tokens))
            or any(n >= runtime.model.visual_token_len for n in visual_counts)
            or (sample_size is None and not 0 < sample_fraction <= 1)):
        raise ValueError('Check text and visual budgets, the sample size, and the generation budget.')
    payload = torch.load(rater_checkpoint, map_location='cpu', weights_only=True)
    if payload['format'] != 'block3_text_rater_v1' or payload['runtime'] != runtime.identity:
        raise ValueError('The text rater checkpoint does not match this SmolVLM backbone.')
    rater = TextRater(payload['width'], payload['hidden']).to(runtime.device).eval()
    rater.load_state_dict(payload['state'], strict=True)
    prepared = Path(prepared)
    predictor = load_after2_predictor(predictor_checkpoint, runtime.model, runtime.identity['checkpoint_sha256'],
                                      {'test.jsonl': digest(prepared / 'test.jsonl')}, runtime.device)
    test = load_test(prepared)
    count = math.floor(len(test) * sample_fraction) if sample_size is None else sample_size
    rows = select(test, count, seed)
    print(f"{len(rows):,} test questions · {dict(Counter(row['question_type'] for row in rows))}")
    stage = Stage(directory, dict(stage='downstream', method='learned_text_rater', runtime=runtime.identity,
                                  execution=runtime.execution, predictor_sha256=digest(predictor_checkpoint),
                                  text_rater_sha256=digest(rater_checkpoint), seed=seed, budgets=list(budgets),
                                  visual_counts=list(visual_counts), max_new_tokens=max_new_tokens), rows)
    results = stage.compute(lambda row: _measure(runtime, row, predictor, rater, budgets, visual_counts,
                                                max_new_tokens))
    summary = summarize_variants(results)
    _json_write(Path(directory) / 'summary.json', summary)
    write_csv(Path(directory) / 'summary.csv', summary)
    return summary
