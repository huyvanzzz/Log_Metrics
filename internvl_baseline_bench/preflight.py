"""Fail-closed numerical checks on the GPU before a configuration generates its 16,817 answers.

Reuses the comparison helpers of internvl_online_pruning.preflight (read-only). Only numerical parity and the
512-step capacity check are done here; no latency, memory or FLOPs are measured.
"""
import gc
import torch
from internvl_benchmark.preflight import _read, eager_oracle
from internvl_online_pruning.preflight import (LOGIT_ATOL, LOGIT_RTOL, _efficient_kernel_probe, _freeze, _logits,
                                               compare_attention_diagnostic, compare_logits, prefix_probe)
from .config import FAMILIES


@torch.inference_mode()
def numerical_preflight(model, tokenizer, rows, cache, method, batch_size, session, progress=None):
    weight = model.get_input_embeddings().weight
    if weight.device.type != 'cuda':
        raise RuntimeError('Production numerical preflight requires CUDA; CPU tests are not GPU validation')
    if len(model.model.layers) != 24 or getattr(model.config, 'num_hidden_layers', None) != 24 \
            or getattr(model.config, 'hidden_size', None) != 2048:
        raise RuntimeError('Production preflight requires the native 24-layer hidden-2048 InternLM2 architecture')
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise RuntimeError('Production numerical preflight requires all model weights in FP16')
    if type(batch_size) is not int or batch_size < 1 or len(rows) < batch_size:
        raise ValueError('Preflight needs real rows for the configured full batch')
    if method['family'] not in FAMILIES:
        raise ValueError('Unknown configuration family')
    report = dict(device=str(weight.device), dtype='float16', method=method, atol=LOGIT_ATOL, rtol=LOGIT_RTOL, checks={})

    def mark(name, value):
        report['checks'][name] = value
        if progress is not None:
            progress(name)

    ordered = sorted(rows, key=lambda row: len(row['input_ids']))
    for label, row in (('short', ordered[0]), ('long', ordered[-1])):
        mark(label + '_cached_uncached', prefix_probe(session, [row], _read(cache, [row])))
    sample = [ordered[-1]]
    projected = _read(cache, sample)
    optimized = _logits(session.prefill(sample, projected, disable_pruning=True, use_cache=False)).detach().cpu()
    with eager_oracle(model):
        native = _logits(session.prefill(sample, projected, disable_pruning=True, use_cache=False))
    mark('allkeep_native_eager', compare_logits(optimized, native, 'all-keep eager/SDPA'))
    mark('last_head', compare_logits(*session.last_head_diagnostic(), 'last-position head'))
    pair = [ordered[0], ordered[-1]] if batch_size >= 2 else [ordered[-1]]
    projected = _read(cache, pair)
    batched = _logits(session.prefill(pair, projected)).detach().cpu()
    frozen = _freeze(session)
    mark('batched_single', [
        compare_logits(batched[i:i + 1], _logits(session.prefill(
            [row], projected[i:i + 1], frozen_stages={k: v[i:i + 1] for k, v in frozen.items()})),
            'batched/single frozen selections') for i, row in enumerate(pair)])
    if method['family'] in ('mvpruner', 'fastv'):
        short = [ordered[0]]
        session.prefill(short, _read(cache, short))
        observations = session.attention_diagnostics()
        if not observations:
            raise RuntimeError('Missing native selection-layer attention observations; preflight cannot pass')
        mark('selection_layer_attention', [compare_attention_diagnostic(a, b) for a, b in observations])
    mark('efficient_kernels', _efficient_kernel_probe(session, sample, _read(cache, sample), weight.device))
    gc.collect()
    torch.cuda.empty_cache()
    from .engine import generate_batch
    longest = ordered[-batch_size:]
    # Fixed 512-step capacity check only; the real generation stops at natural EOS.
    result = generate_batch(model, tokenizer, longest, _read(cache, longest), method, session=session,
                            max_new_tokens=512, force_steps=True)
    torch.cuda.synchronize(weight.device)
    if len(result) != batch_size or any(len(r['generated_ids']) != 512 for r in result):
        raise RuntimeError('Configured-batch 512-token check did not complete; no automatic batch reduction')
    mark('configured_batch_512_steps', dict(batch_size=batch_size))
    report['passed'] = True
    return report
