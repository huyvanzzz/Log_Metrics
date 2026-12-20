import json
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from drivemm_baseline import attention, prompt, store
from scripts import build_drivemm_attention_notebook as builder


def test_book():
    book = builder.make_notebook()
    assert book == json.loads((builder.ROOT / 'notebooks' / builder.NOTEBOOK).read_text(encoding='utf8'))
    cells = [''.join(c['source']) for c in book['cells']]
    assert 'activate_source(RUNTIME' in cells[1] and 'attention.py' in cells[1]
    assert 'drivemm_attention_run' in cells[2] and 'cache-drivemm-test/versions/1' in cells[2]
    assert 'attention=True' in cells[5] and 'verify(DRIVE_RUN)' in cells[9]


def test_question_span():
    tokens = [-200, 2] * 6 + [-200, 11, 12, -200, 13, 14, 15]
    def preprocess(*args, **kwargs):
        return {'input_ids': torch.tensor([tokens])}
    ids, span = prompt.build_input_ids('Q', None, preprocess, with_span=True)
    assert ids == prompt.build_input_ids('Q', None, preprocess)
    assert ids[slice(*span)] == [11, 12]
    assert ids[-1] == 14


@torch.inference_mode()
def test_sdpa_matches_full_eager_attention_with_left_padding():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, intermediate_size=48, attn_implementation='sdpa')
    model = LlamaForCausalLM(cfg).eval()
    ids = [[-200, 1] * 6 + [2] * n + [3, 4, 5] for n in (2, 38)]
    width = max(map(len, ids))
    size = width + 12
    mask = torch.ones(2, size, dtype=torch.long)
    mask[0, :36] = 0
    x = torch.randn(2, size, 32)
    opts = dict(inputs_embeds=x, attention_mask=mask, use_cache=False)
    normal = model(**opts).logits
    with attention.capture(ids, [[12, 14], [12, 50]], 2, patches=2) as results:
        observed = model(**opts).logits
        model(inputs_embeds=x[:, :1], use_cache=False)
    torch.testing.assert_close(normal, observed, rtol=0, atol=0)
    cfg._attn_implementation = 'eager'
    reference = LlamaForCausalLM(cfg).eval()
    reference.load_state_dict(model.state_dict())
    full = reference(**opts, output_attentions=True).attentions
    for layer, weights in enumerate(full):
        for i, pad in enumerate((36, 0)):
            visual = [pad + 4 * cam + j for cam in range(6) for j in range(2)]
            matrix = weights[i].mean(0)[:, visual]
            expected = torch.stack((matrix[-1], matrix[pad + 24:-3].mean(0))).reshape(2, 6, 2)
            torch.testing.assert_close(results[layer][i], expected.half(), atol=2e-5, rtol=1e-3)


def test_shard_resume_and_integrity(tmp_path):
    config = store.init_run(tmp_path, {'capture': 'test'}, sample_ids=['q0', 'q1'], layers=2)
    records = [dict(eval_id=e) for e in (1, 0)]
    maps = [torch.rand(2, 2, 6, 729).half() for _ in range(2)]
    attention.save_batch(tmp_path, config, records, maps)
    assert not store.committed(tmp_path, config)
    store.commit(tmp_path, config, 0, records, 2)
    assert attention.verify(tmp_path) == 2
    info = json.loads((tmp_path / 'attention/index.json').read_text())['records']['0']
    path = tmp_path / 'attention' / info['file']
    with np.load(path) as data:
        np.testing.assert_array_equal(data['mean'][info['row'], 1], maps[1][1, 1].numpy())
    path.write_bytes(b'truncated')
    with pytest.raises(ValueError, match='incomplete'):
        store.committed(tmp_path, config)


def test_worker_captures_once_and_resumes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from drivemm_baseline import model, worker
    from drivemm_baseline.files import write_json
    from drivemm_cache import cache
    config = store.init_run(tmp_path, {'capture': 'test'}, sample_ids=['q0'], layers=1, frame_of={'0': 0})
    write_json(tmp_path / 'inputs.json', dict(input_ids={'0': [-200] * 6 + [10, 11, 12]},
                                              question_spans={'0': [6, 8]}))
    write_json(tmp_path / 'calibration.json', dict(fingerprint=config['fingerprint'], gpu=None,
                                                  selected={'batch_size': 1}))
    path = tmp_path / 'execution.json'
    write_json(path, dict(output=str(tmp_path), drive=str(tmp_path), device='cpu',
                          model_dir='mock', cache_dir='mock', batch_size=1))
    monkeypatch.setattr(worker, 'environment', lambda paths: {'gpu': None})
    monkeypatch.setattr(cache, 'CacheReader', lambda *a, **kw: SimpleNamespace(features=np.zeros((1, 6, 729, 1))))
    monkeypatch.setattr(model, 'load_model', lambda *a, **kw: torch.nn.Linear(1, 1))
    monkeypatch.setattr(prompt, 'prepare_tokenizer', lambda *a: SimpleNamespace(decode=lambda *a, **kw: 'ok'))
    calls = []

    def generate(*args, **kwargs):
        calls.append(1)
        q = torch.ones(1, 1, 4383, 2)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        return [[2]], [True]

    monkeypatch.setattr(model, 'generate_batch', generate)
    worker.run(path)
    worker.run(path)
    assert calls == [1]
    assert attention.verify(tmp_path) == 1
