"""CPU tests for internvl_prune2drive: Prune2Drive (153 visual tokens) as an adapter of internvl_efficiency.

Timing numbers need the real RTX 4090; these tests check the token choice, the session and the plumbing on the tiny
native InternLM2 of test_internvl_efficiency.
"""
import subprocess
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from test_internvl_efficiency import (FakeCache, RecordingClock, TINY_LLM, find_bash, native_type,  # noqa: F401
                                      tiny24, tiny_rows)

ROOT = Path(__file__).resolve().parents[1]
COUNTS_2B = [58, 16, 26, 26, 11, 16]          # Front, Front-Left, Front-Right, Back, Back-Left, Back-Right
NAME = 'prune2drive_153'


def reference_tfps(states, k):
    """Sequential T-FPS of origin/duong-ablation internvl_driving_pruners/prune2drive.py (copied as the oracle)."""
    n = states.shape[0]
    normalized = F.normalize(states, p=2, dim=1)
    dist = 1 - normalized @ normalized.T
    dist.fill_diagonal_(float('inf'))
    selected = torch.zeros(n, dtype=torch.bool)
    first = int(dist.min(dim=1).values.argmax())
    selected[first] = True
    result = [first]
    for _ in range(k - 1):
        nearest = dist[selected].min(dim=0).values
        nearest[selected] = float('-inf')
        nxt = int(nearest.argmax())
        selected[nxt] = True
        result.append(nxt)
    return result


# ------------------------------------------------------------------ budgets

def test_view_counts_follow_the_8b_ratios_matched_by_camera_name():
    from internvl_benchmark.cache import CAMERAS
    from internvl_prune2drive import config
    # drivelmm_o1_select/config.py on branch drivelmm-o1: AUTHOR_RATIOS in the order FL, F, FR, BR, B, BL.
    order_8b = ('Front-Left', 'Front', 'Front-Right', 'Back-Right', 'Back', 'Back-Left')
    ratios_8b = dict(zip(order_8b, (0.06, 0.22, 0.10, 0.06, 0.10, 0.04)))
    counts_8b = dict(zip(order_8b, (16, 58, 26, 16, 26, 11)))
    assert config.RATIOS == ratios_8b
    assert dict(zip(CAMERAS, config.view_counts())) == counts_8b
    assert config.view_counts() == COUNTS_2B and sum(config.view_counts()) == config.KEEP == 153
    assert (config.NAME, config.CUT_LAYER, config.TOKENS_PER_VIEW) == (NAME, 1, 256)


# ------------------------------------------------------------------ T-FPS

@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_parallel_tfps_picks_the_same_tokens_in_the_same_order_as_the_sequential_rule(dtype, seed):
    from internvl_prune2drive.tfps import farthest_point_sampling
    torch.manual_seed(seed)
    base = torch.randn(6, 8, 64)
    features = (base.repeat_interleave(32, 1) + 0.5 * torch.randn(6, 256, 64)).to(dtype)   # clustered, like images
    picked = farthest_point_sampling(features, COUNTS_2B)
    assert [p.tolist() for p in picked] == [reference_tfps(features[v], k) for v, k in enumerate(COUNTS_2B)]


def test_tfps_never_reads_a_value_back_to_the_host(monkeypatch):
    """On CUDA any of these calls waits for the GPU, which would be timed as selection."""
    from internvl_prune2drive.tfps import select_views
    visual = torch.randn(1, 1536, 16)

    def forbidden(*args, **kwargs):
        raise AssertionError('host synchronisation inside T-FPS')

    with monkeypatch.context() as patch:
        for name in ('item', 'tolist', 'nonzero', '__int__', '__bool__', '__index__', 'cpu', 'numpy'):
            patch.setattr(torch.Tensor, name, forbidden)
        picked = select_views(visual, COUNTS_2B)
    assert picked.shape == (1, 153)


def test_select_views_returns_sorted_visual_ids_with_the_count_of_every_view():
    from internvl_prune2drive.tfps import select_views
    torch.manual_seed(5)
    visual = torch.randn(2, 1536, 16)
    picked = select_views(visual, COUNTS_2B)
    assert picked.shape == (2, 153)
    for row in range(2):
        ids = picked[row].tolist()
        assert ids == sorted(set(ids))
        assert [sum(i // 256 == v for i in ids) for v in range(6)] == COUNTS_2B
        expected = sorted(v * 256 + i for v, k in enumerate(COUNTS_2B)
                          for i in reference_tfps(visual[row, v * 256:(v + 1) * 256], k))
        assert ids == expected
    for bad in ([1] * 5, [0] + [1] * 5, [257] + [1] * 5):
        with pytest.raises(ValueError):
            select_views(visual, bad)
    with pytest.raises(ValueError):
        select_views(visual[:, :-1], COUNTS_2B)


# ------------------------------------------------------------------ session

def build(model, rows, clock=None, new=6):
    from internvl_efficiency.metrics import make_clock
    from internvl_prune2drive.session import Prune2DriveAdapter
    return Prune2DriveAdapter().build_session(model, max_prompt_length=max(len(r['input_ids']) for r in rows),
                                              max_new_tokens=new, clock=clock or make_clock('cpu'))


def prefill(session, row, cache):
    return session.prefill_staged(session.stage(row, [cache[row['feature_index']]]))


def test_prefill_runs_layer_0_full_and_layers_1_to_23_with_153_tokens(tiny24):
    rows, cache = tiny_rows(1), FakeCache()
    session = build(tiny24, rows)
    entering, positions = {}, {}

    def capture(i):
        def hook(module, args, kwargs):                       # returns None: the inputs are left unchanged
            entering[i], positions[i] = args[0].clone(), kwargs['position_ids'].clone()
        return hook

    hooks = [tiny24.model.layers[i].register_forward_pre_hook(capture(i), with_kwargs=True) for i in (0, 1, 23)]
    try:
        logits, past = prefill(session, rows[0], cache)
    finally:
        for hook in hooks:
            hook.remove()
    n = len(rows[0]['input_ids'])
    assert session.total == 1536 and session.layer_counts == [1536] + [153] * 23
    assert [p[0].shape[-2] for p in past] == [n] + [n - 1536 + 153] * 23
    chosen = session.stages['1'][0].tolist()
    assert [sum(i // 256 == v for i in chosen) for v in range(6)] == COUNTS_2B
    # text tokens stay, kept visual tokens keep their original RoPE positions and order
    image = rows[0]['image_positions']
    kept = [0] + [image[i] for i in chosen] + list(range(image[-1] + 1, n))
    assert positions[1][0].tolist() == kept and positions[23][0].tolist() == kept
    # the choice is the sequential T-FPS of every view on the hidden states entering layer 1
    assert entering[1].shape[1] == len(kept)
    session.close()
    full = {}
    hook = tiny24.model.layers[1].register_forward_pre_hook(lambda module, args: full.__setitem__(1, args[0].clone()))
    reference = build(tiny24, rows)
    try:
        reference._run_prefill(reference.stage(rows[0], [cache[0]])['state'], use_cache=False, disable_pruning=True,
                               record=False)
    finally:
        hook.remove()
        reference.close()
    visual = full[1][0, image]
    expected = sorted(v * 256 + i for v, k in enumerate(COUNTS_2B)
                      for i in reference_tfps(visual[v * 256:(v + 1) * 256], k))
    assert chosen == expected
    torch.testing.assert_close(entering[1][0, 1:154], visual[chosen], atol=0, rtol=0)


def test_cached_prefill_and_decode_equal_the_uncached_recompute_with_the_same_tokens(tiny24):
    rows, cache = tiny_rows(1), FakeCache()
    projected = [cache[0]]
    session = build(tiny24, rows)
    with torch.inference_mode():
        logits, _ = prefill(session, rows[0], cache)
        stages = {k: v.clone() for k, v in session.stages.items()}
        cached, token, generated = [logits], logits[:, -1].argmax(-1), []
        for _ in range(3):
            generated.append(token)
            logits = session.decode(token)
            cached.append(logits)
            token = logits[:, -1].argmax(-1)
        ids = torch.stack(generated, 1)
        for steps, got in enumerate(cached):
            if steps == 0:
                expected = session.recompute(rows, projected, ids[:, :0], frozen_stages=stages)
            else:
                expected = session.recompute(rows, projected, ids[:, :steps], frozen_stages=stages)
            torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    session.close()


def test_close_restores_the_model(tiny24):
    forwards = [layer.attention.forward for layer in tiny24.model.layers]
    session = build(tiny24, tiny_rows(1))
    assert tiny24.model.layers[0].attention.forward != forwards[0]
    session.close()
    assert [layer.attention.forward for layer in tiny24.model.layers] == forwards


def test_measure_sample_reports_selection_counts_kv_and_flops_with_one_prefill_sync(tiny24):
    from internvl_efficiency.metrics import kv_cache_mb, layer_prefill_flops
    from internvl_efficiency.runner import measure_sample
    rows, cache, log = tiny_rows(1), FakeCache(), []
    session = build(tiny24, rows, RecordingClock(log), new=4)
    result = measure_sample(session, rows[0], cache, session.clock, decode_steps=3, check_kv=True,
                            kv_geometry=dict(kv_heads=2, head_dim=8, dtype_bytes=4), flops_config=TINY_LLM)
    n = len(rows[0]['input_ids'])
    lens = [n] + [n - 1536 + 153] * 23
    assert result['layer_counts'] == [1536] + [153] * 23 and result['avg_visual_tokens'] == pytest.approx(210.625)
    assert result['selection_ms'] > 0.0 and result['prefill_ms'] >= result['selection_ms']
    assert result['prefill_flops'] == pytest.approx(layer_prefill_flops(lens, config=TINY_LLM))
    assert result['kv_cache_mb'] == pytest.approx(kv_cache_mb(lens, kv_heads=2, head_dim=8, dtype_bytes=4))
    assert log.count('sync') == 1 + 3                            # one for prefill (none inside it) + one per step
    assert log[:log.index('sync') + 1] == ['record'] * 4 + ['sync']    # prefill pair around the selection pair
    session.close()


# ------------------------------------------------------------------ registration, CLI, script

@pytest.fixture
def clean_registry():
    from internvl_efficiency import adapters
    before = dict(adapters.REGISTRY)
    yield
    adapters.REGISTRY.clear()
    adapters.REGISTRY.update(before)


def test_importing_the_package_registers_nothing(clean_registry):
    import internvl_prune2drive  # noqa: F401
    import internvl_prune2drive.__main__  # noqa: F401
    import internvl_prune2drive.session  # noqa: F401
    from internvl_efficiency import config
    assert NAME not in config.known_configs()


def test_register_adapters_adds_the_configuration_once(clean_registry):
    from internvl_efficiency import config
    from internvl_prune2drive.session import register_adapters
    register_adapters()
    register_adapters()
    assert config.known_configs() == list(config.CONFIGS) + [NAME]
    assert config.validate_configs([NAME, 'base']) == ['base', NAME]


def test_main_registers_and_measures_only_prune2drive_by_default(clean_registry, monkeypatch):
    from internvl_efficiency import config, runner
    from internvl_prune2drive import __main__ as cli
    calls = []
    monkeypatch.setattr(runner, 'main', lambda argv: calls.append(argv))
    cli.main(['--output-dir', 'o'])
    cli.main(['--output-dir', 'o', '--configs', 'base', NAME])
    cli.main(['--output-dir', 'o', '--configs=base'])
    assert calls == [['--output-dir', 'o', '--configs', NAME], ['--output-dir', 'o', '--configs', 'base', NAME],
                     ['--output-dir', 'o', '--configs=base']]
    assert NAME in config.known_configs()
    assert runner.parse_args(calls[0]).decode_steps == 32


def test_submit_script_is_valid_bash_and_keeps_its_own_output_folder():
    script = ROOT / 'scripts' / 'rtx_4090' / 'submit_efficiency_p2d.sh'
    raw = script.read_bytes()
    text = raw.decode('utf-8')
    assert b'\r' not in raw and text.startswith('#!/usr/bin/env bash') and 'set -euo pipefail' in text
    for wanted in ('python3 -m internvl_prune2drive', 'my_internvl/outputs_p2d', 'efficiency_sample_ids_2000.json',
                   'samples.jsonl', 'result.json', 'run_info.txt', 'environment.json', 'trap', 'internvl2-5-2b-benchmark',
                   'transformers==4.46.3', '--decode-steps 32'):
        assert wanted in text, wanted
    assert text.count('nvidia-smi ||') == 2                        # GPU state before and after the measurement
    done = subprocess.run([find_bash(), '-n', script.relative_to(ROOT).as_posix()], cwd=ROOT, capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 0, done.stderr
