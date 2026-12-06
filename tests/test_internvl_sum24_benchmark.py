import numpy as np
import pytest
from internvl_sum24.state import publish_run, benchmark_store, config_complete


def fixture_run(root):
    rows = [dict(sample_id=f's{i}', eval_id=i, question='q', answer='a', feature_index=0) for i in range(3)]
    run = publish_run(root, dict(policy=dict(k=2, batch_size=2, test_count=3, probing_count=0),
                      identities=dict(top_k='top', base='base'), files={}), rows, [])
    folder = root/'benchmark'/'top_k'; folder.mkdir(parents=True)
    np.save(folder/'selection.npy', np.tile(np.array([[0, 1535]], dtype=np.uint16), (3, 1)))
    return run, rows


@pytest.mark.parametrize('name', ['top_k', 'base'])
def test_full_test_fixed_batches_resume_and_configuration_membership(tmp_path, name):
    from internvl_sum24.benchmark import execute_benchmark
    run, rows = fixture_run(tmp_path)
    cache = [np.zeros((6, 256, 2048), dtype=np.float16)]
    calls = []
    def generate(model, tokenizer, batch, projected, *, name):
        calls.append([r['sample_id'] for r in batch])
        assert all(('selection' in r) == (name == 'top_k') for r in batch)
        return [dict(prediction='x', generated_ids=[92542], generated_length=1, stop_reason='eos') for r in batch]
    first = execute_benchmark(tmp_path, run, name, rows, None, None, cache, generate_fn=generate)
    assert calls == [['s0', 's1'], ['s2']]
    assert len(first) == 3 and config_complete(tmp_path, run, name)
    from internvl_benchmark.store import read_json
    timing = read_json(tmp_path/'benchmark'/name/'timing.json')
    assert timing['continuous'] and not timing['resumed'] and timing['generated_rows'] == 3
    execute_benchmark(tmp_path, run, name, rows, None, None, cache, generate_fn=generate)
    assert len(calls) == 2
    assert read_json(tmp_path/'benchmark'/name/'timing.json') == timing
    assert benchmark_store(tmp_path, run, name).finalized_rows() == first


def test_oom_propagates_without_batch_fallback_or_partial_commit(tmp_path):
    from internvl_sum24.benchmark import execute_benchmark
    run, rows = fixture_run(tmp_path)
    def oom(*args, **kwargs): raise RuntimeError('CUDA out of memory')
    with pytest.raises(RuntimeError, match='out of memory'):
        execute_benchmark(tmp_path, run, 'base', rows, None, None,
                          [np.zeros((6, 256, 2048), dtype=np.float16)], generate_fn=oom)
    assert benchmark_store(tmp_path, run, 'base').load(0) is None


def test_full_test_count_and_selection_fail_before_generation(tmp_path):
    from internvl_sum24.benchmark import execute_benchmark
    run, rows = fixture_run(tmp_path)
    with pytest.raises(ValueError, match='every test row'):
        execute_benchmark(tmp_path, run, 'base', rows[:2], None, None, [])
    np.save(tmp_path/'benchmark'/'top_k'/'selection.npy', np.zeros((3, 2), dtype=np.uint16))
    with pytest.raises(ValueError, match='order'):
        execute_benchmark(tmp_path, run, 'top_k', rows, None, None, [])


@pytest.mark.parametrize('name,pruned', [('top_k', True), ('base', False)])
def test_generation_natural_eos_explicit_policy_and_assigned_compaction(monkeypatch, name, pruned):
    import torch
    import internvl_benchmark.adapter as adapter
    from internvl_sum24.benchmark import generate_batch
    def fuse(*args, **kwargs):
        assert kwargs['topk'] is pruned
        return dict(input_ids=torch.ones(2, 3, dtype=torch.long))
    monkeypatch.setattr(adapter, 'fuse_and_compact', fuse)
    class Model:
        def generate(self, **kwargs):
            policy = kwargs['generation_config']
            assert policy.do_sample is False and policy.num_beams == 1
            assert policy.max_new_tokens == 512 and policy.min_new_tokens == 0
            assert policy.eos_token_id == 92542 and policy.forced_eos_token_id is None
            assert 'logits_processor' not in kwargs
            return torch.tensor([[1, 1, 1, 7, 92542, 2], [1, 1, 1, 8, 9, 10]])
    class Tokenizer:
        def decode(self, ids, **kwargs): return str(ids)
    result = generate_batch(Model(), Tokenizer(), [{}, {}], [None, None], name=name)
    assert result[0]['generated_ids'] == [7, 92542] and result[0]['stop_reason'] == 'eos'
    assert result[1]['generated_ids'] == [8, 9, 10] and result[1]['stop_reason'] == 'length'


def test_batch_single_preflight_comparison_normalizes_reference_device():
    import torch
    from internvl_sum24.preflight import batch_single_parity
    actual = torch.tensor([[[1., 2., 3.]], [[3., 2., 1.]]])
    result = batch_single_parity(actual, {7: actual[0:1].clone(), 9: actual[1:2].clone()}, [7, 9])
    assert result['batch_single_7']['max_absolute_error'] == 0
    assert result['batch_single_9']['max_absolute_error'] == 0


def test_preflight_rejects_math_only_kernel_evidence():
    from types import SimpleNamespace
    from internvl_sum24.preflight import efficient_kernel_names
    with pytest.raises(RuntimeError, match='No efficient CUDA SDPA'):
        efficient_kernel_names([SimpleNamespace(key='aten::_scaled_dot_product_attention_math')])
    assert efficient_kernel_names([SimpleNamespace(key='aten::_scaled_dot_product_flash_attention')])
