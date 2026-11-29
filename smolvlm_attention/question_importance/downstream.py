"""Compare chosen prompt-only raters with final-query and full-visual baselines."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter
import re

import torch

from smolvlm_attention.data import _json_write
from smolvlm_attention.posprune_ablation.decoder import generate
from smolvlm_inference.cache import digest
from .data import Stage, artifact, load_test, select
from .evaluation import top_k, write_csv
from .methods import SCORERS, Scoring, curves, selected_attention


def select_raters(values, *, rule, percent):
    eligible = [(i, score) for i, score in enumerate(values) if score is not None]
    if not eligible:
        raise ValueError('The selected method returned no eligible raters.')
    if rule == 'mean':
        threshold = mean(value for _, value in eligible)
        return [i for i, value in eligible if value >= threshold]
    ranked = sorted(eligible, key=lambda item: (-item[1], item[0]))
    return [i for i, _ in ranked[:top_k(len(values), percent)]]


def answer_quality(prediction, expected):
    def tokens(text):
        # Keep decimals and identifiers intact while ignoring case and punctuation separators.
        return re.findall(r'\w+(?:\.\w+)*', text.casefold())

    pred, gold = tokens(prediction), tokens(expected)
    common = sum((Counter(pred) & Counter(gold)).values())
    return dict(exact_match=float(pred == gold), token_f1=2 * common / max(1, len(pred) + len(gold)))


def _variant(runtime, inputs, generation, expected, layer, *, keep=None, scorer=None):
    tokens, timing, details = generate(runtime.model, inputs, generation, layer,
                                       method=None if keep is None else 'raw', count=keep,
                                       attention_scorer=scorer)
    prediction = runtime.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]
    return dict(prediction=prediction, **answer_quality(prediction, expected), **timing,
                visual_indices=None if details is None else details[0]['picks'])


@torch.inference_mode()
def measure(runtime, row, spec, *, layer, scoring_layer, keep_counts, rule, percent, max_new_tokens):
    device = runtime.device
    example = runtime.prepare(row, with_answer=False)
    inputs = dict(input_ids=example.ids, attention_mask=torch.ones_like(example.ids),
                  visual_features=example.features)
    generation = dict(max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    scoring = Scoring(runtime, example, layers=None if scoring_layer is None else [scoring_layer])
    variants = curves(scoring, spec)
    if scoring_layer not in variants:
        raise ValueError('Specify the one-based evaluation layer for a layered method.')
    raters = select_raters(variants[scoring_layer], rule=rule, percent=percent)
    queries = example.question[raters]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    scoring_ms = 1000 * (perf_counter() - start)

    def aggregate(attn, kwargs, _valid, _last, visual):
        rows = selected_attention(attn, kwargs['hidden_states'], kwargs['position_embeddings'], queries)
        return rows[:, visual[0]].mean(0, keepdim=True)

    expected = row['answer']
    full = _variant(runtime, inputs, generation, expected, layer)
    results = [dict(variant='full_visual', keep=runtime.model.visual_token_len,
                    scoring_ms=0.0, generation_plus_scoring_ms=full['latency_ms'], agreement_with_full=True, **full)]
    for keep in keep_counts:
        for variant, scorer in (('final_prompt', None), ('selected_raters', aggregate)):
            result = _variant(runtime, inputs, generation, expected, layer, keep=keep, scorer=scorer)
            overhead = scoring_ms if scorer is not None else 0.0
            results.append(dict(variant=variant, keep=keep, scoring_ms=overhead,
                                generation_plus_scoring_ms=result['latency_ms'] + overhead,
                                agreement_with_full=result['prediction'] == full['prediction'], **result))
    return dict(question_tokens=example.tokens, rater_indices=raters, variants=results)


def run_downstream(runtime, prepared, reference, evaluation, output, *, method, sample_size,
                   seed=43, keep_counts=(192, 96, 48), prune_layer=3, scoring_layer=None,
                   rater_rule='top_percent', rater_percent=20, max_new_tokens=128):
    reference_manifest, _ = artifact(reference, 'reference')
    evaluation_manifest, scored = artifact(evaluation, 'evaluation')
    ref_path = Path(reference) / 'results.json'
    if (evaluation_manifest['reference_sha256'] != digest(ref_path)
            or evaluation_manifest['rows'] != reference_manifest['rows']
            or evaluation_manifest['runtime'] != runtime.identity):
        raise ValueError('Supply matching reference, evaluation, and runtime artifacts.')
    spec = next((item for item in evaluation_manifest['methods'] if item['name'] == method), None)
    if spec is None:
        raise ValueError('Select a method by name from the completed evaluation.')
    _, needs_answer, _ = SCORERS[spec['scorer']]
    if needs_answer:
        raise ValueError('Downstream generation requires a prompt-only scorer. Ground-truth methods are diagnostics.')
    evaluated = {curve['layer'] for curve in next(iter(scored.values()))['curves'] if curve['method'] == method}
    if scoring_layer not in evaluated:
        raise ValueError('Choose an evaluated one-based layer for the scorer, or None for a layer-independent scorer.')
    counts = list(keep_counts)
    if (not counts or len(set(counts)) != len(counts)
            or any(type(n) is not int or not 1 <= n < runtime.model.visual_token_len for n in counts)
            or type(prune_layer) is not int or not 1 <= prune_layer < len(runtime.text.layers)
            or rater_rule not in ('mean', 'top_percent')
            or type(rater_percent) is not int or not 1 <= rater_percent <= 100
            or type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError('Check pruning layer, visual budgets, rater rule, and generation budget.')
    rows = select(load_test(prepared), sample_size, seed, exclude=reference_manifest['rows'])
    stage = Stage(output, dict(stage='downstream', runtime=runtime.identity, execution=runtime.execution, method=spec,
                              evaluation_sha256=digest(Path(evaluation) / 'results.json'), seed=seed,
                              keep_counts=counts, prune_layer=prune_layer, scoring_layer=scoring_layer,
                              rater_rule=rater_rule, rater_percent=rater_percent, max_new_tokens=max_new_tokens), rows)
    results = stage.compute(lambda row: measure(runtime, row, spec, layer=prune_layer, scoring_layer=scoring_layer,
                                                keep_counts=counts, rule=rater_rule, percent=rater_percent,
                                                max_new_tokens=max_new_tokens))
    groups = defaultdict(list)
    for result in results:
        for variant in result['variants']:
            groups[variant['variant'], variant['keep']].append(variant)
    fields = ('exact_match', 'token_f1', 'agreement_with_full', 'latency_ms', 'scoring_ms', 'generation_plus_scoring_ms')
    summary = [dict(variant=name, keep=keep, questions=len(items),
                    **{field: mean(row[field] for row in items) for field in fields})
               for (name, keep), items in groups.items()]
    _json_write(Path(output) / 'summary.json', summary)
    write_csv(Path(output) / 'summary.csv', summary)
    return summary
