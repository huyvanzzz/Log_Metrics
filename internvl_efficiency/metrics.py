"""Measurement primitives: clocks, analytic FLOPs, KV cache size, speedups and token-weighted aggregation."""
import statistics
import time

from .config import DTYPE_BYTES, HEAD_DIM, KV_HEADS, LLM


# ------------------------------------------------------------------ clocks (same record()/elapsed_time() interface)

class _CpuEvent:
    def __init__(self):
        self.time = None

    def record(self):
        self.time = time.perf_counter()

    def elapsed_time(self, end):
        if self.time is None or end.time is None:
            raise RuntimeError('Event was not recorded')
        return (end.time - self.time) * 1000.0


class CpuClock:
    """Wall-clock stand-in used by CPU tests; the real runs use CudaClock."""

    def event(self):
        return _CpuEvent()

    def synchronize(self):
        pass


class CudaClock:
    """CUDA events: record() only enqueues a marker, so no host/GPU synchronisation is added by timing."""

    def __init__(self, device='cuda:0'):
        import torch
        self.torch, self.device = torch, device

    def event(self):
        return self.torch.cuda.Event(enable_timing=True)

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)


def make_clock(device):
    return CudaClock(device) if str(device).startswith('cuda') else CpuClock()


# ------------------------------------------------------------------ FLOPs and KV cache

def layer_prefill_flops(layer_seq_lens, *, overhead_flops=0.0, config=LLM, final_logits=1):
    """Analytic LLM prefill FLOPs when layer ``i`` runs on ``layer_seq_lens[i]`` tokens.

    Same per-layer terms as ``internvl_router.flops.llm_prefill_flops`` (QKV, attention scores and values, output
    projection, gated MLP) plus the final-token logits; equal to it when every layer has the same length."""
    if len(layer_seq_lens) != config['layers']:
        raise ValueError(f'Expected {config["layers"]} layer lengths, got {len(layer_seq_lens)}')
    hidden, intermediate = config['hidden'], config['intermediate']
    d, kv = config['heads'] * config['head_dim'], config['kv_heads'] * config['head_dim']
    total = 0
    for n in layer_seq_lens:
        total += 2 * n * hidden * (d + 2 * kv) + 4 * n * n * d + 2 * n * d * hidden + 3 * 2 * n * hidden * intermediate
    return float(total + final_logits * 2 * hidden * config['vocab'] + overhead_flops)


def kv_cache_mb(layer_seq_lens, *, kv_heads=KV_HEADS, head_dim=HEAD_DIM, dtype_bytes=DTYPE_BYTES):
    """Post-prefill K+V cache size, batch size 1."""
    return 2 * dtype_bytes * kv_heads * head_dim * sum(layer_seq_lens) / 1024 ** 2


def actual_kv_mb(past):
    """Bytes held by the K and V tensors of ``past`` (one ``(k, v)`` pair per layer), in MB."""
    return sum(t.numel() * t.element_size() for pair in past for t in pair) / 1024 ** 2


# ------------------------------------------------------------------ speedups and aggregation

def speedup(base, method):
    """``base / method``; None when either side is missing or the method value is not positive."""
    if base is None or method is None or method <= 0:
        return None
    return base / method


def aggregate(records):
    """Per-config statistics from per-sample records. Decode time per token is token weighted
    (sum of decode times over sum of decode steps); the plain mean over samples that decoded is logged too."""
    if not records:
        raise ValueError('No records to aggregate')
    n = len(records)
    mean = lambda key: sum(r[key] for r in records) / n
    steps = sum(r['decode_steps'] for r in records)
    per_sample = [r['decode_ms_total'] / r['decode_steps'] for r in records if r['decode_steps'] > 0]
    return dict(
        n_samples=n,
        tokens=mean('avg_visual_tokens'),
        prefill_ms=mean('prefill_ms'),
        prefill_ms_median=statistics.median(r['prefill_ms'] for r in records),
        selection_ms=mean('selection_ms'),
        decode_ms_per_token=(sum(r['decode_ms_total'] for r in records) / steps) if steps else None,
        decode_ms_per_token_sample_mean=(sum(per_sample) / len(per_sample)) if per_sample else None,
        decode_steps_total=steps,
        zero_step_samples=sum(r['decode_steps'] == 0 for r in records),
        mean_generated_length=mean('generated_length'),
        prefill_flops=mean('prefill_flops'),
        kv_cache_mb=mean('kv_cache_mb'),
    )
