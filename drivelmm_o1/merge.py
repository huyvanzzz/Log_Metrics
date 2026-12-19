"""Merge the checkpoint's unmerged LoRA into the base weights, once, right after loading (in memory, nothing is written to disk).

Why: with the adapters left unmerged every decode step runs 160 extra LoRA branches (5 modules x 32 layers); merged, a step is
one matmul per module. Precision: each module is merged on its own in fp32 (`W + scale * B @ A`) and rounded to the weight dtype
ONCE, so the only difference from the unmerged model is that one rounding (bf16 in production). Same idea as
Visualize-InternVL2_5-2B/internvl_analysis/merge_worker.py (per-module fp32 merge, independent oracle), but the adapters live
inside the checkpoint shards and the target dtype is the run dtype.

The merge is checked three ways: (1) the module set is exactly 5 x layers and nothing else; (2) every update is compared with
peft's own `get_delta_weight` (an independent computation, so a wrong scale or a transposed factor is caught); (3) when a probe
text is given, the logits before and after the merge are compared (non-finite or top-1 agreement < 0.8 aborts, long before any
GPU time is spent on generation)."""
import time

import torch

TARGETS = ('attention.wqkv', 'attention.wo', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3')
ADAPTER = 'default'
ORACLE_RELATIVE_ERROR = 0.02      # peft computes B@A in the weight dtype (bf16 rounds at ~0.4%); a wrong scale or factor is >= 50%
TOP1_MIN = 0.8                    # guard against gross bugs only; the printed numbers are what to look at
PROBE_TOKENS = 128


def adapted_modules(language_model):
    return [(name, module) for name, module in language_model.named_modules() if hasattr(module, 'lora_A') and ADAPTER in module.lora_A]


def make_probe(tokenizer, samples, max_tokens=PROBE_TOKENS):
    """Real question text (no image) from the first samples, cut to `max_tokens`: a cheap, representative input for the before/after check."""
    text = '\n'.join(s['question'] for s in samples[:8])
    ids = tokenizer(text, return_tensors='pt')['input_ids'][:, :max_tokens]
    if ids.shape[1] < 8:
        raise ValueError('probe text is too short to compare logits')
    return ids


@torch.no_grad()
def _logits(language_model, ids):
    device = next(language_model.parameters()).device
    return language_model(input_ids=ids.to(device), use_cache=False).logits.float().cpu()


def _parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def merge_lora(model, probe_ids=None):
    """Merge in place. `model.language_model` is replaced by the plain language model (no LoRA modules left). Returns a report dict."""
    started = time.time()
    language_model = model.language_model
    modules = adapted_modules(language_model)
    layers = int(language_model.config.num_hidden_layers)
    names = [name for name, _ in modules]
    if not modules:
        raise ValueError('no LoRA modules found: nothing to merge (is this the unmerged DriveLMM-o1 checkpoint?)')
    if len(modules) != len(TARGETS) * layers or any(not any(n.endswith('.' + t) for t in TARGETS) for n in names):
        raise ValueError(f'expected exactly {len(TARGETS)} x {layers} adapted modules ({TARGETS}); got {len(modules)}: {names[:3]}...')
    device = next(language_model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    parameters_before = _parameters(language_model)
    lora_parameters = sum(p.numel() for n, p in language_model.named_parameters() if '.lora_' in n)
    before = _logits(language_model, probe_ids) if probe_ids is not None else None

    worst_oracle = 0.0
    for name, module in modules:
        weight = module.get_base_layer().weight
        a, b = module.lora_A[ADAPTER].weight, module.lora_B[ADAPTER].weight
        update = (b.float() @ a.float()) * float(module.scaling[ADAPTER])
        if not bool(torch.isfinite(update).all()):
            raise FloatingPointError(f'non-finite LoRA update in {name}')
        reference = module.get_delta_weight(ADAPTER).float()          # independent oracle (peft's own formula)
        error = float((update - reference).norm() / update.norm().clamp_min(1e-12)) if float(update.norm()) > 0 else float(reference.norm())
        if error > ORACLE_RELATIVE_ERROR:
            raise ValueError(f'{name}: merged update disagrees with peft get_delta_weight (relative error {error:.3g})')
        worst_oracle = max(worst_oracle, error)
        merged = weight.float() + update
        if not bool(torch.isfinite(merged).all()):
            raise FloatingPointError(f'non-finite merged weight in {name}')
        weight.copy_(merged.to(weight.dtype))                          # the single rounding to the run dtype
        del update, reference, merged

    model.language_model = language_model.unload()                     # drop the LoRA modules, keep the written weights
    language_model = model.language_model
    leftovers = [n for n, _ in language_model.named_parameters() if 'lora' in n]
    if leftovers:
        raise RuntimeError(f'LoRA parameters survived the merge: {leftovers[:3]}')
    parameters_after = _parameters(language_model)
    if parameters_after != parameters_before - lora_parameters:
        raise RuntimeError(f'parameter count after merge {parameters_after} != {parameters_before} - {lora_parameters}')
    if any(not bool(torch.isfinite(p).all()) for p in language_model.parameters()):
        raise FloatingPointError('non-finite weights after the merge')

    report = dict(method='fp32 per module, one rounding to the weight dtype, in memory', modules=len(modules), weight_dtype=str(weight.dtype),
                  lora_parameters=lora_parameters, parameters_after=parameters_after, oracle_relative_error_max=worst_oracle)
    if before is not None:
        after = _logits(language_model, probe_ids)
        if not bool(torch.isfinite(after).all()):
            raise FloatingPointError('non-finite logits after the merge')
        top1 = float((before.argmax(-1) == after.argmax(-1)).float().mean())
        diff = (before - after).abs()
        report.update(probe_tokens=int(probe_ids.shape[1]), logit_max_abs_diff=float(diff.max()), logit_mean_abs_diff=float(diff.mean()),
                      logit_reference_mean_abs=float(before.abs().mean()), top1_agreement=top1)
        if top1 < TOP1_MIN:
            raise ValueError(f'merge changed the predictions too much: top-1 agreement {top1:.3f} < {TOP1_MIN} {report}')
    if device.type == 'cuda':
        report['cuda_peak_allocated_gib'] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3)
    report['seconds'] = round(time.time() - started, 2)
    return report


def format_report(report):
    keys = ('modules', 'weight_dtype', 'seconds', 'oracle_relative_error_max', 'probe_tokens', 'logit_max_abs_diff', 'logit_mean_abs_diff',
            'logit_reference_mean_abs', 'top1_agreement', 'cuda_peak_allocated_gib')
    return 'LoRA merged: ' + ', '.join(f'{k}={report[k]:.4g}' if isinstance(report.get(k), float) else f'{k}={report[k]}' for k in keys if k in report)
