"""Compare the frozen after2 MLP using selected and final prompt queries."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
import math
import re

import torch

from smolvlm_attention.data import _json_write
from smolvlm_attention.posprune_ablation.decoder import generate
from smolvlm_attention.posprune_ablation.predictor import load_after2_predictor, score_query_union
from smolvlm_inference.cache import digest
from .data import Stage, load_test, select
from .evaluation import write_csv
from .methods import Scoring


PRUNE_LAYER = 3


def select_raters(values, cutoff):
    """Keep the shortest score-ranked prefix reaching the requested attention mass."""
    if not values or not all(math.isfinite(score) and score >= 0 for score in values):
        raise ValueError('TI-Final must return finite, nonnegative scores for all question tokens.')
    order = sorted(range(len(values)), key=lambda i: -values[i])
    total = sum(values)
    weights = values if total > 0 else [1.0] * len(values)
    threshold = cutoff * (total if total > 0 else len(values))
    retained = 0.0
    for i, index in enumerate(order):
        retained += weights[index]
        if retained >= threshold:
            return order[:i+1]
    return order


def answer_quality(prediction, expected):
    def tokens(text):
        # Keep decimals and identifiers intact while ignoring case and punctuation separators.
        return re.findall(r'\w+(?:\.\w+)*', text.casefold())

    pred, gold = tokens(prediction), tokens(expected)
    common = sum((Counter(pred) & Counter(gold)).values())
    return dict(exact_match=float(pred == gold), token_f1=2 * common / max(1, len(pred) + len(gold)))


def _variant(runtime, inputs, generation, expected, *, keep, **options):
    tokens, timing, details = generate(runtime.model, inputs, generation, PRUNE_LAYER, count=keep, **options)
    prediction = runtime.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
    return dict(prediction=prediction, **answer_quality(prediction, expected), **timing,
                visual_indices=details[0]['picks'])


@torch.inference_mode()
def measure(runtime, row, predictor, *, scoring_layer, keep_counts, baseline_keep, cutoff, random_seed, max_new_tokens):
    device = runtime.device
    example = runtime.prepare(row, with_answer=False)
    inputs = dict(input_ids=example.ids, attention_mask=torch.ones_like(example.ids),
                  visual_features=example.features)
    generation = dict(max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    scoring = Scoring(runtime, example, layers=[scoring_layer])
    raters = select_raters(scoring.textual[1][scoring_layer], cutoff)
    final_query = example.prompt_length - 1
    queries = torch.cat((example.question[raters], example.question.new_tensor([final_query])))[None]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    scoring_ms = 1000 * (perf_counter() - start)

    random_order = Random(f'{random_seed}:{row["eval_id"]}').sample(range(runtime.model.visual_token_len),
                                                                     baseline_keep)

    def fixed_random_scores(_attn, _kwargs, _valid, _last, visual):
        scores = torch.zeros_like(visual)
        scores[:, random_order] = torch.arange(baseline_keep, 0, -1, device=visual.device)
        return scores

    expected = row['answer']
    baseline = _variant(runtime, inputs, generation, expected, keep=baseline_keep,
                        method='predictor_topk', predictor=predictor)
    results = [dict(variant='final_query_mlp', keep=baseline_keep, scoring_ms=0.0,
                    generation_plus_scoring_ms=baseline['latency_ms'], agreement_with_final_query=True, **baseline)]
    random = _variant(runtime, inputs, generation, expected, keep=baseline_keep,
                      method='raw', attention_scorer=fixed_random_scores)
    results.append(dict(variant='random', keep=baseline_keep, scoring_ms=0.0,
                        generation_plus_scoring_ms=random['latency_ms'],
                        agreement_with_final_query=random['prediction'] == baseline['prediction'], **random))
    score_union = partial(score_query_union, predictor)
    for keep in keep_counts:
        result = _variant(runtime, inputs, generation, expected, keep=keep, method='predictor_topk',
                          predictor=score_union, predictor_queries=queries)
        results.append(dict(variant='ti_final_plus_final_query_mlp', keep=keep, scoring_ms=scoring_ms,
                            generation_plus_scoring_ms=result['latency_ms'] + scoring_ms,
                            agreement_with_final_query=result['prediction'] == baseline['prediction'], **result))
    return dict(question_tokens=example.tokens, rater_indices=raters,
                mlp_query_positions=queries[0].tolist(), variants=results)


def run_downstream(runtime, prepared, output, *, predictor_checkpoint, sample_size=None, sample_fraction=.5,
                   seed=43, random_seed=44, keep_counts=(16, 32), baseline_keep=32, scoring_layer=20,
                   rater_cutoff=.84, max_new_tokens=128):
    counts = list(keep_counts)
    if (not counts or len(set(counts)) != len(counts)
            or any(type(n) is not int or not 1 <= n < runtime.model.visual_token_len for n in (*counts, baseline_keep))
            or type(scoring_layer) is not int or not 1 <= scoring_layer <= len(runtime.text.layers)
            or not 0 < rater_cutoff <= 1
            or type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError('Check visual budgets, the TI-Final layer and mass cutoff, and generation budget.')
    test = load_test(prepared)
    if sample_size is None:
        if type(sample_fraction) not in (int, float) or not 0 < sample_fraction <= 1:
            raise ValueError('Sample fraction must be in (0, 1].')
        target_size = math.floor(len(test) * sample_fraction)
    else:
        target_size = sample_size
    rows = select(test, target_size, seed)
    type_counts = dict(sorted(Counter(row['question_type'] for row in rows).items()))
    print(f'Running {len(rows):,} downstream questions from a full test split of {len(test):,}.')
    print(f'Question types: {type_counts}')
    predictor = load_after2_predictor(predictor_checkpoint, runtime.model, runtime.identity['checkpoint_sha256'],
                                      {'test.jsonl': digest(Path(prepared) / 'test.jsonl')}, runtime.device)
    stage = Stage(output, dict(stage='downstream', runtime=runtime.identity, execution=runtime.execution,
                              method='ti_final_plus_final_query_mlp', predictor_sha256=digest(predictor_checkpoint),
                              sampling=dict(test_count=len(test), sample_size=len(rows),
                                            sample_fraction=sample_fraction if sample_size is None else None,
                                            question_type_counts=type_counts), seed=seed,
                              random_seed=random_seed, keep_counts=counts, baseline_keep=baseline_keep,
                              prune_layer=PRUNE_LAYER, scoring_layer=scoring_layer, rater_cutoff=rater_cutoff,
                              max_new_tokens=max_new_tokens), rows)
    results = stage.compute(lambda row: measure(runtime, row, predictor, scoring_layer=scoring_layer,
                                                keep_counts=counts, baseline_keep=baseline_keep, cutoff=rater_cutoff,
                                                random_seed=random_seed, max_new_tokens=max_new_tokens))
    summary = summarize_variants(results)
    _json_write(Path(output) / 'summary.json', summary)
    write_csv(Path(output) / 'summary.csv', summary)
    return summary


def summarize_variants(results):
    groups = defaultdict(list)
    for result in results:
        for variant in result['variants']:
            groups[variant['variant'], variant['keep']].append(variant)
    fields = ('exact_match', 'token_f1', 'agreement_with_final_query', 'latency_ms', 'first_token_step_ms',
              'scoring_ms', 'generation_plus_scoring_ms')
    return [dict(variant=name, keep=keep, questions=len(items),
                 **{field: mean(row[field] for row in items) for field in fields})
            for (name, keep), items in groups.items()]
