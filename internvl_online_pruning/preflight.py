"""Fail-closed numerical checks before either online benchmark is timed."""
import gc
import torch
from internvl_benchmark.preflight import eager_oracle, _read

LOGIT_ATOL = 0.1
LOGIT_RTOL = 0.01


def compare_logits(actual, expected, label):
    """Compare on CPU to avoid retaining the vocabulary logits on GPU."""
    from internvl_analysis.parity import compare_logits as parity
    a,b=actual.detach().cpu().float(),expected.detach().cpu().float()
    try:
        result=parity(a,b,atol=LOGIT_ATOL,rtol=LOGIT_RTOL)
    except ValueError as exc:
        raise RuntimeError(f'{label} numerical parity failed: {exc}') from exc
    result['max_abs']=result['max_absolute_error']
    result['max_rel']=float(((a-b).abs()/b.abs().clamp_min(1e-6)).max())
    return result


def compare_attention_diagnostic(actual, expected):
    if actual.dtype != torch.float16 or expected.dtype != torch.float16:
        raise RuntimeError('Stage-2 attention diagnostic must use FP16')
    if actual.shape != expected.shape:
        raise RuntimeError('Stage-2 attention diagnostic shape mismatch')
    a, b = actual.detach().cpu().float(), expected.detach().cpu().float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError('Stage-2 attention must contain finite FP16 values')
    try:
        torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-2)
    except AssertionError as exc:
        raise RuntimeError(f'Stage-2 native attention parity failed: {exc}') from exc
    return {'max_abs': float((a-b).abs().max())}


def _logits(value):
    if isinstance(value, tuple):
        return value[0]
    return value.logits if hasattr(value, 'logits') else value


def _freeze(session):
    return {key: value.detach().clone() for key, value in session.stages.items()}


@torch.inference_mode()
def prefix_probe(session, rows, projected):
    """Gather cached prefixes first, then recompute exactly those token IDs."""
    logits = _logits(session.prefill(rows, projected))
    frozen = _freeze(session)
    tokens = torch.empty((len(rows), 0), dtype=torch.long, device=logits.device)
    prefixes = [(tokens.clone(), logits.detach().cpu())]
    for _ in range(4):
        token = logits[:, -1].argmax(-1, keepdim=True)
        tokens = torch.cat((tokens, token), dim=1)
        logits = _logits(session.decode(token))
        prefixes.append((tokens.clone(), logits.detach().cpu()))
    return [compare_logits(cached, _logits(session.recompute(rows, projected, ids,
                frozen_stages=frozen)), f'cached/uncached prefix {ids.shape[1]}')
            for ids, cached in prefixes]


def _efficient_kernel_probe(session, rows, projected, device):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profiler:
        logits = _logits(session.prefill(rows, projected))
        session.decode(logits[:, -1].argmax(-1, keepdim=True))
        torch.cuda.synchronize(device)
    kernels = sorted({event.key for event in profiler.key_averages()
                      if any(word in event.key.lower() for word in ('attention', 'fmha'))})
    if any('attention_math' in key.lower() for key in kernels) or not any(
            'flash' in key.lower() or 'efficient' in key.lower() for key in kernels):
        raise RuntimeError(f'Efficient CUDA SDPA kernel not proven: {kernels}')
    return kernels


@torch.inference_mode()
def numerical_preflight(model, tokenizer, rows, cache, method, batch_size, session, progress=None):
    weight = model.get_input_embeddings().weight
    if weight.device.type != 'cuda':
        raise RuntimeError('Production numerical preflight requires CUDA; CPU tests are not GPU validation')
    if len(model.model.layers)!=24 or getattr(model.config,'num_hidden_layers',None)!=24 or getattr(model.config,'hidden_size',None)!=2048:
        raise RuntimeError('Production preflight requires native24-layer hidden2048 InternLM2 architecture')
    if any(parameter.is_floating_point() and parameter.dtype != torch.float16
           for parameter in model.parameters()):
        raise RuntimeError('Production numerical preflight requires all model weights FP16')
    if type(batch_size) is not int or batch_size<1 or len(rows)<batch_size or not rows:
        raise ValueError('Preflight needs real rows for the configured full batch')
    method_name=method['name'] if isinstance(method,dict) else method
    if method_name not in ('mvpruner','v2drop'):raise ValueError('Unknown online pruning method')
    report = {'device': str(weight.device), 'dtype': 'float16', 'method': method,
              'atol': LOGIT_ATOL, 'rtol': LOGIT_RTOL, 'checks': {}}
    def mark(name, value):
        report['checks'][name] = value
        if progress is not None:
            progress(name)
    ordered = sorted(rows, key=lambda row: len(row['input_ids']))
    for label, row in [('short', ordered[0]), ('long', ordered[-1])]:
        sample = [row]
        projected = _read(cache, sample)
        mark(label+'_cached_uncached', prefix_probe(session, sample, projected))
    sample = [ordered[-1]]
    projected = _read(cache, sample)
    optimized = _logits(session.prefill(sample, projected, disable_pruning=True,use_cache=False)).detach().cpu()
    with eager_oracle(model):
        native = _logits(session.prefill(sample, projected, disable_pruning=True,use_cache=False))
    mark('allkeep_native_eager', compare_logits(optimized, native, 'all-keep eager/SDPA'))
    diagnostic = getattr(session, 'last_head_diagnostic', None)
    if diagnostic is None:
        raise RuntimeError('Missing last-head native diagnostic; preflight cannot pass')
    mark('last_head', compare_logits(*diagnostic(), 'last-position head'))
    pair = [ordered[0], ordered[-1]] if batch_size>=2 else [ordered[-1]]
    projected = _read(cache, pair)
    batched = _logits(session.prefill(pair, projected)).detach().cpu()
    frozen = _freeze(session)
    metrics = []
    for index, row in enumerate(pair):
        per_row = {key: value[index:index+1] for key, value in frozen.items()}
        single = _logits(session.prefill([row], projected[index:index+1], frozen_stages=per_row))
        metrics.append(compare_logits(batched[index:index+1], single, 'batched/single frozen selections'))
    mark('batched_single', metrics)
    # Stage-2 diagnostics must be captured during a genuine pruned prefill.
    diagnostic_rows = [ordered[0]]
    session.prefill(diagnostic_rows, _read(cache, diagnostic_rows))
    if method_name == 'mvpruner':
        diagnostic = getattr(session, 'attention_diagnostics', None)
        observations = diagnostic() if diagnostic is not None else []
        if not observations:
            raise RuntimeError('Missing native stage-2 attention observations; preflight cannot pass')
        mark('stage2_native_attention', [compare_attention_diagnostic(a, b) for a, b in observations])
    mark('efficient_kernels', _efficient_kernel_probe(session, sample, _read(cache, sample), weight.device))
    gc.collect()
    torch.cuda.empty_cache()
    from .engine import generate_batch
    longest = ordered[-batch_size:]
    torch.cuda.reset_peak_memory_stats(weight.device)
    # Fixed 512-step diagnostic only. Timed generation uses natural EOS.
    result = generate_batch(model, tokenizer, longest, _read(cache, longest), method,
                            session=session, max_new_tokens=512, force_steps=True)
    torch.cuda.synchronize(weight.device)
    if len(result) != batch_size or any(len(record['generated_ids']) != 512 for record in result):
        raise RuntimeError('Configured-batch 512-token stress did not complete; no automatic reduction allowed')
    mark('configured_batch_quota512', {'batch_size': batch_size,
        'peak_allocated': torch.cuda.max_memory_allocated(weight.device),
        'peak_reserved': torch.cuda.max_memory_reserved(weight.device)})
    report['passed'] = True
    return report
