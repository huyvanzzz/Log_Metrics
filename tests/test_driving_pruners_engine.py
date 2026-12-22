"""Equivalence tests for the mid-LLM pruning engine on a tiny native InternLM2."""
import urllib.request

import pytest
import torch
from transformers import GenerationConfig

URL = 'https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
IMG, EOS_TINY = 9, 63


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from internvl_benchmark.adapter import build_adapter
    p = tmp_path_factory.mktemp('native_engine')
    for name in ['modeling_internlm2.py', 'configuration_internlm2.py']:
        try:
            (p / name).write_bytes(urllib.request.urlopen(URL + name, timeout=30).read())
        except OSError as exc:
            pytest.skip(f'Pinned native source unavailable: {exc}')
    cls = get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM', str(p))
    cfg = get_class_from_dynamic_module('configuration_internlm2.InternLM2Config', str(p))
    torch.manual_seed(0)
    model = cls(cfg(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).eval()
    return build_adapter(model)


def make_batch(model, lengths=((3, 5), (1, 2)), views=2, per_view=4):
    """Rows: prefix text, views*per_view image tokens, question text; unequal lengths."""
    from internvl_benchmark.adapter import fuse_and_compact
    torch.manual_seed(1)
    rows = []
    for prefix, question in lengths:
        ids = [1] + [5 + j for j in range(prefix)] + [IMG] * (views * per_view) + [20 + j for j in range(question)] + [62]
        image = [j for j, v in enumerate(ids) if v == IMG]
        rows.append(dict(input_ids=ids, image_positions=image))
    projected = [torch.randn(views, per_view, 32) for _ in rows]
    return rows, projected, fuse_and_compact(model, rows, projected, topk=False)


def hf_generate(model, fused, steps):
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=steps, eos_token_id=EOS_TINY,
                           pad_token_id=2, use_cache=True)
    out = model.generate(**fused, generation_config=cfg)
    return out[:, fused['input_ids'].shape[1]:].tolist()


def test_keep_all_plan_matches_native_generate(tiny):
    from internvl_driving_pruners.engine import generate
    rows, projected, fused = make_batch(tiny)
    expected = hf_generate(tiny, fused, 6)
    observed = {}

    def observe(ctx):
        observed['layer'] = ctx.layer
        return None
    got, info = generate(tiny, fused, rows, {2: observe}, max_new_tokens=6, eos=EOS_TINY)
    assert got == expected
    assert observed['layer'] == 2 and info['kept'] == {}


def test_layer0_prune_matches_existing_topk_path(tiny):
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_driving_pruners.engine import generate
    rows, projected, fused = make_batch(tiny)
    keep = [[0, 3, 5, 6], [1, 2, 7]]
    selected = [dict(r, selection=k) for r, k in zip(rows, keep)]
    expected = hf_generate(tiny, fuse_and_compact(tiny, selected, projected, topk=True), 6)
    got, info = generate(tiny, fused, rows, {0: lambda ctx: keep}, max_new_tokens=6, eos=EOS_TINY)
    assert got == expected
    assert info['kept'][0] == keep
    assert info['visual_alive'][0] == [4, 3]


def test_mid_layer_cached_decode_matches_recompute(tiny):
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_driving_pruners.engine import decode_step, prefill
    rows, projected, fused = make_batch(tiny)
    plan = {1: lambda ctx: [[0, 2, 4], [1, 6]], 3: lambda ctx: [[2, 4], [6]]}
    logits, caches, segments, layer_segment, info = prefill(tiny, fused, rows, plan)
    assert layer_segment == [0, 1, 1, 2]
    assert info['visual_alive'] == [[8, 8], [3, 2], [3, 2], [2, 1]]
    assert caches[0][0].shape[-2] == fused['input_ids'].shape[1]
    lengths = fused['original_lengths']
    generated = []
    for step in range(3):
        token = logits[:, -1].argmax(-1)
        generated.append(token)
        logits = decode_step(tiny, token[:, None], (lengths + step)[:, None], caches, segments, layer_segment)
    # Recompute from scratch: prompt + generated tokens as plain text, same plan.
    extra = torch.stack(generated, 1).tolist()
    longer = [dict(r, input_ids=r['input_ids'] + e) for r, e in zip(rows, extra)]
    refused = fuse_and_compact(tiny, longer, projected, topk=False)
    reference, *_ = prefill(tiny, refused, longer, plan)
    torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-4)


def test_context_attention_matches_native_eager(tiny):
    from internvl_driving_pruners.engine import PruneContext, initial_state
    rows, projected, fused = make_batch(tiny)
    seen = {}

    def grab(ctx):
        seen['ctx'] = ctx
        return None
    from internvl_driving_pruners.engine import prefill
    prefill(tiny, fused, rows, {2: grab})
    ctx = seen['ctx']
    layer = tiny.model.layers[2]
    x = layer.attention_norm(ctx.hidden)
    mask4d = tiny.model._prepare_decoder_attention_mask(ctx.state.mask, x.shape[:2], x, 0)
    _, weights, _ = layer.attention._native_forward(hidden_states=x, attention_mask=mask4d,
                                                     position_ids=ctx.state.positions, output_attentions=True)
    for row in range(len(rows)):
        queries = ctx.question(row)
        got = ctx.attention(row, queries)
        want = weights[row, :, queries].float().mean(0)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
        assert torch.allclose(got.sum(-1), torch.ones(len(queries)), atol=1e-5)
    assert isinstance(ctx, PruneContext) and initial_state is not None


def _linger(jobs, root, seconds, state):
    """A real child process standing in for a worker of job 'old', with the given status."""
    import subprocess
    import sys
    from internvl_benchmark.store import atomic_json
    p = subprocess.Popen([sys.executable, '-c', f'import time; time.sleep({seconds})'])
    jobs._PROCESSES[p.pid] = p
    atomic_json(root / 'job.json', dict(id='old', kind='teacher', work=[['a']]))
    atomic_json(root / 'worker0.json', dict(pid=p.pid, rank=0, job='old', log='x'))
    atomic_json(root / 'status0.json', dict(rank=0, job='old', state=state))
    return p


def test_launch_waits_for_finished_workers_to_exit(tmp_path, monkeypatch):
    """Regression: 'done' is written before the worker exits; the next phase must not see a running job."""
    import types
    from internvl_driving_pruners import jobs
    p = _linger(jobs, tmp_path, 2, 'done')
    started = []
    monkeypatch.setattr(jobs.subprocess, 'Popen', lambda *a, **k: started.append(a) or types.SimpleNamespace(pid=10 ** 7))
    job = jobs.launch(tmp_path, 'benchmark', [['cfg']])
    assert job['kind'] == 'benchmark' and len(started) == 1 and p.poll() is not None


def test_await_exit_terminates_only_finished_lingering_workers(tmp_path):
    import pytest
    from internvl_driving_pruners import jobs
    p = _linger(jobs, tmp_path, 60, 'done')
    assert jobs.await_exit(tmp_path, timeout=1) == 1 and p.poll() is not None
    q = _linger(jobs, tmp_path, 60, 'running')
    try:
        with pytest.raises(RuntimeError, match='different job'):
            jobs.launch(tmp_path, 'benchmark', [['cfg']])
        with pytest.raises(RuntimeError, match='still running'):
            jobs.await_exit(tmp_path, timeout=1)
    finally:
        q.kill()
        q.wait()


def test_launch_puts_each_worker_on_the_requested_gpu(tmp_path, monkeypatch):
    """TPE: one sequential worker per budget, each budget on its own GPU."""
    import types
    from internvl_driving_pruners import jobs
    envs = []
    monkeypatch.setattr(jobs.subprocess, 'Popen',
                        lambda *a, **k: envs.append(k['env']['CUDA_VISIBLE_DEVICES']) or types.SimpleNamespace(pid=10 ** 7 + len(envs)))
    jobs.launch(tmp_path / 'a', 'tpe', [['tpe']], gpus=[1])
    jobs.launch(tmp_path / 'b', 'benchmark', [['x'], ['y']])
    assert envs == ['1', '0', '1']
