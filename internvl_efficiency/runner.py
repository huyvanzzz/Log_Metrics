"""Measurement harness: one sample at a time on one GPU, batch size 1, greedy decoding for a fixed number of steps.

Per sample: stage the inputs (not timed) -> record(start) -> prefill -> record(end) -> ONE synchronize ->
exactly ``decode_steps`` decode steps (EOS ignored), each bracketed by its own event pair and synchronised. Nothing in here depends on which
method is measured; methods plug in through ``adapters``.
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
from .metrics import CudaClock, actual_kv_mb, aggregate, kv_cache_mb, layer_prefill_flops, make_clock
from .sampling import prepare_sample_file, select_rows


# ------------------------------------------------------------------ model geometry and checks

def model_geometry(model):
    """KV geometry and FLOPs configuration read from the loaded language model."""
    cfg = model.config
    heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // heads
    kv_heads = getattr(cfg, 'num_key_value_heads', heads)
    dtype_bytes = model.get_input_embeddings().weight.element_size()
    kv = dict(kv_heads=kv_heads, head_dim=head_dim, dtype_bytes=dtype_bytes)
    flops = dict(hidden=cfg.hidden_size, layers=cfg.num_hidden_layers, heads=heads, kv_heads=kv_heads,
                 head_dim=head_dim, intermediate=cfg.intermediate_size, vocab=cfg.vocab_size)
    return kv, flops


def assert_kv_matches(past, layer_seq_lens, *, kv_heads, head_dim, dtype_bytes):
    """The analytic KV size must equal the bytes of the real post-prefill K/V tensors."""
    expected = kv_cache_mb(layer_seq_lens, kv_heads=kv_heads, head_dim=head_dim, dtype_bytes=dtype_bytes)
    actual = actual_kv_mb(past)
    if abs(expected - actual) >= config.KV_TOLERANCE_MB:
        raise AssertionError(f'KV cache size mismatch: formula {expected:.6f} MB vs tensors {actual:.6f} MB')


# ------------------------------------------------------------------ one sample

def check_decode_steps(decode_steps):
    if type(decode_steps) is not int or decode_steps < 1:
        raise ValueError(f'decode_steps must be an integer >= 1, got {decode_steps!r}')


def measure_sample(session, row, cache, clock, *, decode_steps=config.DECODE_STEPS, check_kv=False, kv_geometry=None,
                   flops_config=None):
    """Measure prefill, selection and exactly ``decode_steps`` decode steps of one question (EOS is ignored)."""
    check_decode_steps(decode_steps)
    if decode_steps + 1 > session.max_new_tokens:
        raise ValueError(f'decode_steps={decode_steps} exceeds the session KV capacity (max_new_tokens='
                         f'{session.max_new_tokens}, needs decode_steps + 1)')
    kv_geometry = kv_geometry or dict(kv_heads=config.KV_HEADS, head_dim=config.HEAD_DIM,
                                      dtype_bytes=config.DTYPE_BYTES)
    projected = [np.asarray(cache[row['feature_index']])]       # cache read and host copy happen before any timer
    prepared = session.stage(row, projected)                    # host-to-device transfer, also before the timer

    prefill_start, prefill_end = clock.event(), clock.event()
    prefill_start.record()
    logits, past = session.prefill_staged(prepared)
    prefill_end.record()
    clock.synchronize()                                         # the only synchronisation of the prefill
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
        sample_id=row['sample_id'], feature_index=row['feature_index'], prompt_length=prompt_length,
        prefill_ms=prefill_ms, selection_ms=selection_ms,
        decode_steps=decode_steps, decode_ms_total=decode_ms, decode_ms_per_token=decode_ms / decode_steps,
        generated_length=len(generated), generated_ids=generated, stop_reason='fixed_steps',
        layer_counts=counts, avg_visual_tokens=sum(counts) / len(counts),
        prefill_flops=layer_prefill_flops(layer_seq_lens, config=flops_config or config.LLM),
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


def run_config(name, model, rows, cache, clock, output_dir, *, sample, warmup=config.WARMUP,
               decode_steps=config.DECODE_STEPS, resume=True, log=lambda message: None):
    """Measure one configuration on the shared sample. A finished configuration is skipped under ``resume``;
    an unfinished one is measured again from the first sample. A finished result made with another
    ``decode_steps`` (or without one: natural-EOS) is refused, never mixed."""
    check_decode_steps(decode_steps)
    folder = Path(output_dir) / name
    result_path, partial, final = folder / 'result.json', folder / 'samples.partial.jsonl', folder / 'samples.jsonl'
    if resume and result_path.exists():
        done = json.loads(result_path.read_text(encoding='utf-8'))
        if done.get('sample_sha256') != sample['sha256']:
            raise ValueError(f'{name}: result was measured on a different sample '
                             f'({done.get("sample_sha256")} vs {sample["sha256"]}); use a new output directory')
        if done.get('decode_steps') != decode_steps:
            raise ValueError(f'{name}: result was measured with decode_steps={done.get("decode_steps")!r}, not '
                             f'{decode_steps} (natural-EOS results have none); use a new output directory or --no-resume')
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
            measure_sample(session, row, cache, clock, **kw)        # warm-up: caches, allocator, autotune; discarded
        log(f'[{name}] warm-up done ({warmup}); measuring {len(ordered)} samples')
        with partial.open('w', encoding='utf-8') as stream:
            for index, row in enumerate(ordered):
                record = measure_sample(session, row, cache, clock, check_kv=index == 0, **kw)
                records.append(record)
                stream.write(json.dumps(record) + '\n')
                if (index + 1) % 100 == 0:
                    log(f'[{name}] {index + 1}/{len(ordered)}')
    finally:
        session.close()
        del session
        release_memory(clock)
    os.replace(partial, final)
    result = dict(config=name, status='complete', schema=config.SCHEMA, sample_sha256=sample['sha256'],
                  warmup=warmup, decode_steps=decode_steps, kv_geometry=kv_geometry, **aggregate(records))
    _write_json(result_path, result)
    return result


def collect_results(output_dir, sample, configs=None, decode_steps=config.DECODE_STEPS):
    """Completed results on disk for ``sample`` and ``decode_steps`` (every registered method), in canonical order.
    Results of another sample, another ``decode_steps`` or natural-EOS (no ``decode_steps``) are left out."""
    results = {}
    for name in configs or config.known_configs():
        path = Path(output_dir) / name / 'result.json'
        if path.exists():
            value = json.loads(path.read_text(encoding='utf-8'))
            if (value.get('status') == 'complete' and value.get('sample_sha256') == sample['sha256']
                    and value.get('decode_steps') == decode_steps):
                results[name] = value
    return results


# ------------------------------------------------------------------ inputs and environment

def load_inputs(args, output_dir):
    """Rows and execution receipt (model dir, cache receipt).

    The model, cache and prepared test file are always verified through internvl_baseline_bench.artifacts. With
    ``--inputs-jsonl`` the rows are read from that file and must equal the verified rows."""
    from internvl_baseline_bench.artifacts import resolve_inputs
    from internvl_benchmark.store import read_jsonl
    rows, _, execution = resolve_inputs(
        Path(output_dir), adapter_repo=args.adapter_repo or '', adapter_revision=args.adapter_revision or '',
        merged_model_input=args.merged_model_dir or '', projected_cache_input=args.projected_cache_dir or '',
        prepared_input=args.prepared_file or '')
    if args.inputs_jsonl:
        from_file = read_jsonl(args.inputs_jsonl)
        if from_file != rows:
            raise ValueError(f'{args.inputs_jsonl} differs from the rows rebuilt from the verified artifacts')
        rows = from_file
    check_rows(rows)
    return rows, execution


def check_rows(rows):
    """Every row the harness touches must carry the fields the sessions rely on."""
    for row in rows:
        for key in ('sample_id', 'feature_index', 'input_ids', 'image_positions', 'question_positions',
                    'query_position'):
            if key not in row:
                raise ValueError(f'Row {row.get("sample_id")!r} lacks {key}')
        if len(row['image_positions']) != config.VISUAL_TOKENS:
            raise ValueError(f'Row {row["sample_id"]!r}: expected {config.VISUAL_TOKENS} image positions')
        if row['query_position'] != len(row['input_ids']) - 1:
            raise ValueError(f'Row {row["sample_id"]!r}: query_position is not the last prompt token')
        if not row['question_positions']:
            raise ValueError(f'Row {row["sample_id"]!r}: empty question_positions')


def load_acc_types():
    """sample_id -> acc_type from the pinned scoring key (read only, for the representativeness report)."""
    path = Path(__file__).resolve().parents[1] / 'drivevqa_eval' / 'data' / 'test_key.jsonl'
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as stream:
        return {r['sample_id']: r['acc_type'] for r in map(json.loads, stream)}


def configure_cuda(device):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the efficiency benchmark')
    torch.cuda.set_device(torch.device(device))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def collect_environment(args, device, sample):
    def run(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    env = dict(schema=config.SCHEMA, hostname=platform.node(), python=sys.version.split()[0],
               platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), device=device, dtype='float16', batch_size=1,
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
               sdpa_backends=['FLASH_ATTENTION', 'EFFICIENT_ATTENTION'], warmup=args.warmup,
               decode_steps=args.decode_steps, eos_token_id_ignored=config.EOS_TOKEN_ID,
               git_commit=run(['git', 'rev-parse', 'HEAD']),
               sample=dict(sha256=sample['sha256'], count=sample['count'], seed=sample['seed']),
               prefill_scope='LLM only: cached projected visual features, ViT/MLP excluded; includes final norm and '
                             'last-token lm_head; token-selection host synchronisations of the engine are kept',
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
                   nvidia_smi=run(['nvidia-smi', '--query-gpu=name,driver_version,clocks.max.sm,power.limit',
                                   '--format=csv,noheader']))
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
    p = argparse.ArgumentParser(prog='python -m internvl_efficiency', description=__doc__.split('\n')[0])
    p.add_argument('--output-dir', required=True)
    p.add_argument('--sample-ids', help='JSON file with the ordered sample_ids (copied once into the output directory)')
    p.add_argument('--inputs-jsonl', default=None, help='existing inputs.jsonl; verified against the artifacts')
    p.add_argument('--prepared-file', default=None)
    p.add_argument('--merged-model-dir', default=None)
    p.add_argument('--projected-cache-dir', default=None)
    p.add_argument('--adapter-repo', default=None)
    p.add_argument('--adapter-revision', default=None)
    p.add_argument('--configs', nargs='+', default=list(config.CONFIGS))
    p.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmup', type=int, default=config.WARMUP)
    p.add_argument('--decode-steps', type=_positive_int, default=config.DECODE_STEPS,
                   help='fixed decode steps measured per sample after the prefill token (EOS ignored)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configs = config.validate_configs(args.configs)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    log = lambda message: print(message, file=sys.stderr, flush=True)
    configure_cuda(args.device)
    rows, execution = load_inputs(args, output)
    sample = prepare_sample_file(output, rows, source=args.sample_ids, acc_type_by_id=load_acc_types())
    from internvl_benchmark.adapter import load_llm
    from internvl_benchmark.cache import CacheReader
    model = load_llm(execution['model_dir'], args.device)
    model.eval().requires_grad_(False)
    cache, clock = CacheReader(execution['cache_receipt']), make_clock(args.device)
    environment = collect_environment(args, args.device, sample)
    for name in configs:
        run_config(name, model, rows, cache, clock, output, sample=sample, warmup=args.warmup,
                   decode_steps=args.decode_steps, resume=args.resume, log=log)
    from .reporting import write_reports
    results = collect_results(output, sample, decode_steps=args.decode_steps)
    left_out = [n for n in config.known_configs() if (output / n / 'result.json').exists() and n not in results]
    if left_out:
        log(f'Not in the summary (other sample or other decode protocol): {left_out}')
    write_reports(output, results, environment=environment, sample=dict(
        sha256=sample['sha256'], count=sample['count'], seed=sample['seed']))
    log(f'Reports written to {output}')
