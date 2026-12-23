"""Measurement harness: one sample at a time on one GPU, batch size 1, BF16, greedy decoding for a fixed number of steps.

Per sample: stage the inputs (not timed) -> record(start) -> prefill -> record(end) -> ONE synchronize -> exactly
``decode_steps`` decode steps (EOS ignored), each bracketed by its own event pair and synchronised. Nothing in here
depends on which method is measured; methods plug in through ``adapters``.

2B source: internvl_efficiency/runner.py. Adapted inputs: the model is DriveLMM-o1 loaded by drivelmm_o1.model.load_model
(strict load, LoRA merged once, SDPA, ViT dropped), the rows are the quality benchmark's prompts (drivelmm_o1.runner.Engine
.encode + drivelmm_o1_prune.positions) and the visual features are the Part A cache (drivelmm_o1.vision_cache FeatureStore).
"""
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import config
from .adapters import get_adapter
from .metrics import CudaClock, actual_kv_mb, aggregate, kv_cache_mb, layer_prefill_flops, make_clock, model_geometry
from .sampling import prepare_sample_file, select_rows


# ------------------------------------------------------------------ checks

def assert_kv_matches(past, layer_seq_lens, *, kv_heads, head_dim, dtype_bytes):
    """The analytic KV size must equal the bytes of the real post-prefill K/V tensors."""
    expected = kv_cache_mb(layer_seq_lens, kv_heads=kv_heads, head_dim=head_dim, dtype_bytes=dtype_bytes)
    actual = actual_kv_mb(past)
    if abs(expected - actual) >= config.KV_TOLERANCE_MB:
        raise AssertionError(f'KV cache size mismatch: formula {expected:.6f} MB vs tensors {actual:.6f} MB')


def check_decode_steps(decode_steps):
    if type(decode_steps) is not int or decode_steps < 1:
        raise ValueError(f'decode_steps must be an integer >= 1, got {decode_steps!r}')


def check_rows(rows, visual_tokens=config.VISUAL_TOKENS):
    """Every row the harness touches must carry the fields the sessions rely on."""
    for row in rows:
        for key in ('sample_id', 'frame', 'qtype', 'input_ids', 'image_positions', 'question_positions', 'query_position'):
            if key not in row:
                raise ValueError(f'Row {row.get("sample_id")!r} lacks {key}')
        if len(row['image_positions']) != visual_tokens:
            raise ValueError(f'Row {row["sample_id"]!r}: expected {visual_tokens} image positions')
        if row['query_position'] != len(row['input_ids']) - 1:
            raise ValueError(f'Row {row["sample_id"]!r}: query_position is not the last prompt token')
        if not row['question_positions']:
            raise ValueError(f'Row {row["sample_id"]!r}: empty question_positions')


# ------------------------------------------------------------------ one sample

def measure_sample(session, row, store, clock, *, decode_steps=config.DECODE_STEPS, check_kv=False, kv_geometry=None, flops_config=None):
    """Measure prefill, selection and exactly ``decode_steps`` decode steps of one question (EOS is ignored)."""
    check_decode_steps(decode_steps)
    if decode_steps + 1 > session.max_new_tokens:
        raise ValueError(f'decode_steps={decode_steps} exceeds the session KV capacity (max_new_tokens='
                         f'{session.max_new_tokens}, needs decode_steps + 1)')
    if kv_geometry is None or flops_config is None:
        kv_geometry, flops_config = model_geometry(session.model)
    projected = torch.from_numpy(np.array(store.get(row['frame'])))[None]   # cache read and host copy before any timer
    prepared = session.stage(row, projected)                                # host-to-device transfer, also before the timer

    prefill_start, prefill_end = clock.event(), clock.event()
    prefill_start.record()
    logits, past = session.prefill_staged(prepared)
    prefill_end.record()
    clock.synchronize()                                                     # the only synchronisation of the prefill
    prefill_ms = prefill_start.elapsed_time(prefill_end)
    selection_ms = session.selection_ms()

    prompt_length = len(row['input_ids'])
    layer_seq_lens = [prompt_length - session.total + c for c in session.layer_counts]
    if check_kv:
        assert_kv_matches(past, layer_seq_lens, **kv_geometry)
    del past

    token = logits[:, -1].argmax(-1)
    generated = [int(token.item())]
    decode_ms = 0.0
    for _ in range(decode_steps):
        decode_start, decode_end = clock.event(), clock.event()
        decode_start.record()
        logits = session.decode(token)
        decode_end.record()
        clock.synchronize()
        decode_ms += decode_start.elapsed_time(decode_end)
        token = logits[:, -1].argmax(-1)
        generated.append(int(token.item()))

    counts = list(session.layer_counts)
    return dict(
        sample_id=row['sample_id'], frame=row['frame'], prompt_length=prompt_length,
        prefill_ms=prefill_ms, selection_ms=selection_ms,
        decode_steps=decode_steps, decode_ms_total=decode_ms, decode_ms_per_token=decode_ms / decode_steps,
        generated_length=len(generated), generated_ids=generated, stop_reason='fixed_steps',
        layer_counts=counts, avg_visual_tokens=sum(counts) / len(counts),
        prefill_flops=layer_prefill_flops(layer_seq_lens, config=flops_config),
        kv_cache_mb=kv_cache_mb(layer_seq_lens, **kv_geometry))


# ------------------------------------------------------------------ one configuration

def release_memory(clock):
    gc.collect()
    if isinstance(clock, CudaClock):
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _write_json(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=1), encoding='utf-8')
    os.replace(temporary, path)


def run_config(name, model, rows, store, clock, output_dir, *, sample, warmup=config.WARMUP, decode_steps=config.DECODE_STEPS,
               resume=True, log=lambda message: None):
    """Measure one configuration on the shared sample. A finished configuration is skipped under ``resume``; an unfinished
    one is measured again from the first sample. A finished result made with another sample or another ``decode_steps``
    (or without one: natural EOS) is refused, never mixed. ``model``: the language model (InternLM2ForCausalLM)."""
    check_decode_steps(decode_steps)
    folder = Path(output_dir) / name
    result_path, partial, final = folder / 'result.json', folder / 'samples.partial.jsonl', folder / 'samples.jsonl'
    if resume and result_path.exists():
        done = json.loads(result_path.read_text(encoding='utf-8'))
        if done.get('sample_sha256') != sample['sha256']:
            raise ValueError(f'{name}: result was measured on a different sample ({done.get("sample_sha256")} vs {sample["sha256"]}); '
                             'use a new output directory')
        if done.get('decode_steps') != decode_steps:
            raise ValueError(f'{name}: result was measured with decode_steps={done.get("decode_steps")!r}, not {decode_steps} '
                             '(natural-EOS results have none); use a new output directory or --no-resume')
        if done.get('status') == 'complete' and final.exists():
            log(f'[{name}] already complete, skipping')
            return dict(done, skipped=True)
    folder.mkdir(parents=True, exist_ok=True)
    for stale in (partial, final, result_path):
        if stale.exists():
            stale.unlink()

    adapter = get_adapter(name)
    ordered = select_rows(sample['sample_ids'], rows)
    kv_geometry, flops_config = model_geometry(model)
    session = adapter.build_session(model, max_prompt_length=max(len(r['input_ids']) for r in ordered),
                                    max_new_tokens=decode_steps + 1, clock=clock)   # prefill token + decode_steps
    kw = dict(decode_steps=decode_steps, kv_geometry=kv_geometry, flops_config=flops_config)
    records = []
    try:
        for row in [ordered[i % len(ordered)] for i in range(warmup)]:
            measure_sample(session, row, store, clock, **kw)                 # warm-up: caches, allocator, autotune; discarded
        log(f'[{name}] warm-up done ({warmup}); measuring {len(ordered)} samples')
        with partial.open('w', encoding='utf-8') as stream:
            for index, row in enumerate(ordered):
                record = measure_sample(session, row, store, clock, check_kv=index == 0, **kw)
                records.append(record)
                stream.write(json.dumps(record) + '\n')
                if (index + 1) % 100 == 0:
                    log(f'[{name}] {index + 1}/{len(ordered)}')
    finally:
        session.close()
        del session
        release_memory(clock)
    os.replace(partial, final)
    result = dict(config=name, status='complete', schema=config.SCHEMA, sample_sha256=sample['sha256'], warmup=warmup,
                  decode_steps=decode_steps, kv_geometry=kv_geometry, flops_config=flops_config, **aggregate(records))
    _write_json(result_path, result)
    return result


def collect_results(output_dir, sample, configs=None, decode_steps=config.DECODE_STEPS):
    """Completed results on disk for ``sample`` and ``decode_steps`` (every registered method), in canonical order."""
    results = {}
    for name in configs or config.known_configs():
        path = Path(output_dir) / name / 'result.json'
        if path.exists():
            value = json.loads(path.read_text(encoding='utf-8'))
            if value.get('status') == 'complete' and value.get('sample_sha256') == sample['sha256'] and value.get('decode_steps') == decode_steps:
                results[name] = value
    return results


# ------------------------------------------------------------------ inputs and environment

def build_rows(model, tokenizer, samples):
    """One row per question: the exact prompt of the quality benchmark and its positions."""
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_prune.positions import positions
    engine = Engine(model, tokenizer, capture=None, device='cpu')
    rows = []
    for entry in engine.encode_all(samples):
        sample = entry['sample']
        rows.append(dict(sample_id=sample['id'], frame=sample['frame'], qtype=sample['qtype'], input_ids=entry['ids'],
                         **positions(entry, eos_id=engine.eos_id)))
    return rows


def configure_cuda(device):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the efficiency benchmark')
    torch.cuda.set_device(torch.device(device))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def collect_environment(args, device, sample, merge_report=None):
    from drivelmm_o1.sources import REPO, REVISION

    def run(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    env = dict(schema=config.SCHEMA, hostname=platform.node(), python=sys.version.split()[0], platform=platform.platform(),
               torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), device=device,
               dtype=config.DTYPE, batch_size=1, tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
               sdpa_backends=['FLASH_ATTENTION', 'EFFICIENT_ATTENTION'], warmup=args.warmup, decode_steps=args.decode_steps,
               eos_ignored=config.EOS_TEXT, model=dict(repo=REPO, revision=REVISION), merge=merge_report,
               git_commit=run(['git', 'rev-parse', 'HEAD']),
               sample=dict(sha256=sample['sha256'], count=sample['count'], seed=sample['seed']),
               prefill_scope='LLM only (32 InternLM2 layers): cached Part A visual features, ViT/MLP excluded; includes the final '
                             'norm and the last-token lm_head; token-selection host synchronisations of the engine are kept',
               decode_scope=f'fixed {args.decode_steps} decode steps per sample (EOS ignored, unified across datasets), '
                            'one event pair + synchronize per step')
    try:
        import transformers
        env['transformers'] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(device), gpu_capability=list(torch.cuda.get_device_capability(device)),
                   gpu_memory_total_mb=torch.cuda.get_device_properties(device).total_memory // 2 ** 20,
                   nvidia_smi=run(['nvidia-smi', '--query-gpu=name,driver_version,clocks.max.sm,power.limit', '--format=csv,noheader']))
    return env


# ------------------------------------------------------------------ CLI

def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r} is not an integer') from None
    if value < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='python -m drivelmm_o1_efficiency', description=__doc__.split('\n')[0])
    p.add_argument('--output-dir', required=True)
    p.add_argument('--checkpoint-dir', required=True, help='DriveLMM-o1 checkpoint (all shards; LoRA merged after loading)')
    p.add_argument('--cache-dir', required=True, help='Part A feature cache (manifest.json + features.f16)')
    p.add_argument('--sample-ids', help='JSON file with the ordered sample ids (copied once into the output directory)')
    p.add_argument('--limit', type=_positive_int, help='first N questions only (smoke test)')
    p.add_argument('--configs', nargs='+', default=list(config.DEFAULT_CONFIGS))
    p.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmup', type=int, default=config.WARMUP)
    p.add_argument('--decode-steps', type=_positive_int, default=config.DECODE_STEPS,
                   help='fixed decode steps measured per sample after the prefill token (EOS ignored)')
    p.add_argument('--verify-cache', action='store_true', help='check the sha256 of the feature cache first')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configs = config.validate_configs(args.configs)
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731
    configure_cuda(args.device)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.merge import format_report, make_probe
    from drivelmm_o1.model import load_model, load_tokenizer
    from drivelmm_o1.vision_cache.cache import FeatureStore
    samples = load_samples()
    store = FeatureStore.open(args.cache_dir, verify=args.verify_cache)
    tokenizer = load_tokenizer(args.checkpoint_dir)
    model = load_model(args.checkpoint_dir, device=args.device, dtype=getattr(torch, config.DTYPE), drop_vision=True, capture=None,
                       probe_ids=make_probe(tokenizer, samples))
    log(format_report(model.merge_report))
    model.eval().requires_grad_(False)
    rows = build_rows(model, tokenizer, samples)
    check_rows(rows)
    sample = prepare_sample_file(output, rows, source=args.sample_ids, limit=args.limit)
    language_model, clock = model.language_model, make_clock(args.device)
    environment = collect_environment(args, args.device, sample, merge_report=model.merge_report)
    for name in configs:
        run_config(name, language_model, rows, store, clock, output, sample=sample, warmup=args.warmup,
                   decode_steps=args.decode_steps, resume=args.resume, log=log)
    from .reporting import write_reports
    results = collect_results(output, sample, decode_steps=args.decode_steps)
    left_out = [n for n in config.known_configs() if (output / n / 'result.json').exists() and n not in results]
    if left_out:
        log(f'Not in the summary (other sample or other decode protocol): {left_out}')
    write_reports(output, results, environment=environment, sample=dict(sha256=sample['sha256'], count=sample['count'], seed=sample['seed']))
    log(f'Reports written to {output}')
