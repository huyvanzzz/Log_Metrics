"""Tests for internvl_cdpruner algorithm, config, workflow, and notebook."""
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from internvl_benchmark.store import atomic_json, atomic_jsonl, identity, read_json
from internvl_cdpruner.cdpruner import (
    cdpruner_select_sample,
    extract_layer_hidden_states,
    fast_greedy_dpp,
    instruction_positions,
    select_batch,
)
from internvl_cdpruner.config import (
    DEFAULT_LAYERS,
    GENERATION,
    PRE_LLM,
    SCHEMA,
    assignments,
    config_name,
    normalize_layer,
    validate_options,
)
from internvl_cdpruner.data import read_selection, save_cdpruner_selection
from internvl_cdpruner.reporting import bundle_results, finalize_results, score_results
from internvl_cdpruner.runtime import execution_identity, resolve_mode
from internvl_cdpruner.state import initialize
from internvl_cdpruner.worker import execute_config


def test_config_and_validation():
    assert normalize_layer('pre_llm') == PRE_LLM
    assert normalize_layer(-1) == PRE_LLM
    assert normalize_layer(8) == 8
    assert config_name('pre_llm', 64) == 'pre_llm_top_0064'
    assert config_name(8, 64) == 'layer_08_top_0064'
    layers, k, batch, sign = validate_options([-1, 8, 15, 16, 17], 64, 8)
    assert layers == ['pre_llm', 8, 15, 16, 17]
    assert k == 64 and batch == 8 and sign == -1
    assert assignments(DEFAULT_LAYERS) == [['pre_llm', 8, 15], [16, 17]]
    with pytest.raises(ValueError):
        validate_options(['pre_llm', -1], 64, 8)
    with pytest.raises(ValueError):
        validate_options([24], 64, 8)
    with pytest.raises(ValueError):
        validate_options([8], 64, 8, 0)


def test_fast_greedy_dpp_matches_bruteforce_and_handles_duplicates():
    torch.manual_seed(0)
    x = torch.randn(6, 4, dtype=torch.float32)
    x = x / x.norm(dim=-1, keepdim=True)
    kernel = x @ x.t()
    k = 3
    got = fast_greedy_dpp(kernel, k)
    assert got.dtype == np.uint16
    assert got.shape == (k,)
    assert np.all(np.diff(got.astype(np.int32)) > 0)

    # Verify fast_greedy_dpp matches exact step-by-step greedy log-det maximization.
    greedy_subset = []
    remaining = list(range(6))
    for _ in range(k):
        best_i = max(
            remaining,
            key=lambda i: float(torch.linalg.det(kernel[greedy_subset + [i]][:, greedy_subset + [i]]).item()),
        )
        greedy_subset.append(best_i)
        remaining.remove(best_i)
    assert tuple(got.tolist()) == tuple(sorted(greedy_subset))

    # Duplicate / rank-deficient vectors must still yield k unique indices without NaN.
    dup = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    sel = cdpruner_select_sample(dup, torch.tensor([[1.0, 0.0]], dtype=torch.float32), 3)
    assert sel.shape == (3,)
    assert len(set(sel.tolist())) == 3


def test_cdpruner_relevance_sign_and_text_normalization():
    # Token 0 aligned (+1) with query, token 1 opposite (-1) to query.
    vis = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    txt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    sel_pos = cdpruner_select_sample(vis, txt, 1, relevance_sign=1)
    sel_neg = cdpruner_select_sample(vis, txt, 1, relevance_sign=-1)
    assert sel_pos.tolist() == [0]
    assert sel_neg.tolist() == [1]

    # Text token 1 has huge magnitude in [0, 1, 0], token 0 is [1, 0, 0]:
    # normalizing each text token first gives equal weight to [1,0,0] and [0,1,0].
    txt2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 100.0, 0.0]], dtype=torch.float32)
    sel = cdpruner_select_sample(vis, txt2, 2)
    assert len(set(sel.tolist())) == 2


class _TinyLayer(nn.Module):
    def __init__(self, idx, calls):
        super().__init__()
        self.idx = idx
        self.calls = calls
        self.attention = type('Attn', (), {'_rope_seq_len': 0})()

    def forward(self, hidden_states, **kwargs):
        self.calls.append(self.idx)
        return (hidden_states + float(self.idx + 1),)


class _TinyBackbone(nn.Module):
    def __init__(self, num_layers=4):
        super().__init__()
        self.calls = []
        self.layers = nn.ModuleList([_TinyLayer(i, self.calls) for i in range(num_layers)])

    def forward(self, inputs_embeds=None, **kwargs):
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, **kwargs)[0]
        return type('Out', (), {'last_hidden_state': h})()


class _TinyModel(nn.Module):
    def __init__(self, dim=8, num_layers=4):
        super().__init__()
        self.embed = nn.Embedding(1000, dim)
        self.model = _TinyBackbone(num_layers=num_layers)

    def get_input_embeddings(self):
        return self.embed


def test_extract_layer_hidden_states_early_exit():
    model = _TinyModel(dim=8, num_layers=4)
    fused = dict(
        inputs_embeds=torch.zeros((1, 5, 8)),
        attention_mask=torch.ones((1, 5), dtype=torch.long),
        prompt_positions=torch.arange(5)[None],
    )
    h_pre = extract_layer_hidden_states(model, fused, 'pre_llm')
    assert model.model.calls == []
    assert torch.equal(h_pre, fused['inputs_embeds'])

    h_l1 = extract_layer_hidden_states(model, fused, 1)
    assert model.model.calls == [0, 1]
    assert torch.allclose(h_l1, torch.full((1, 5, 8), 3.0))


def test_instruction_positions():
    row = dict(input_ids=[10, 92546, 92546, 92545, 20, 21, 92542], image_positions=[1, 2])
    assert instruction_positions(row) == [4, 5]


def test_end_to_end_selection_execution_and_reporting(tmp_path):
    root = tmp_path / 'out'
    rows = [
        dict(
            sample_id=f's{i}',
            eval_id=i,
            question=f'q{i}',
            answer=f'a{i}',
            input_ids=[10] + [92546] * 1536 + [92545, 20 + i, 92542],
            image_positions=list(range(1, 1537)),
            feature_index=i,
        )
        for i in range(4)
    ]
    exp = dict(
        count=4,
        k=8,
        batch_size=2,
        relevance_sign=-1,
        generation=GENERATION,
        mapping=identity(rows),
        execution=execution_identity(),
    )
    run = initialize(root, exp, rows, ['pre_llm', 1], 'measure')
    atomic_json(root / 'requested.json', dict(layers=['pre_llm', 1], mode='measure'))
    cache = [np.ones((6, 256, 2048), dtype=np.float16) * (i + 1) for i in range(4)]

    def fake_select(model, batch, features, layer, k, relevance_sign=-1):
        return np.tile(np.arange(k, dtype=np.uint16), (len(batch), 1))

    def fake_gen(model, tokenizer, batch, features):
        return [
            dict(prediction=f'pred_{r["eval_id"]}', generated_ids=[10, 92542], generated_length=2, stop_reason='eos')
            for r in batch
        ]

    for layer in ('pre_llm', 1):
        save_cdpruner_selection(root, run, layer, rows, None, cache, select_fn=fake_select)
        sel = read_selection(root / 'configs' / config_name(layer, 8), 4, 8)
        assert sel.shape == (4, 8)
        execute_config(root, run, layer, rows, None, None, cache, 'att0', generate_fn=fake_gen)

    assert resolve_mode(root, 'auto', ['pre_llm', 1], 8, 2) == 'report'
    assert len(finalize_results(root / 'run.json')) == 2

    def fake_scorer(preds, expected_count):
        return dict(metrics=dict(BLEU1=0.5, CIDEr=1.0))

    summary = score_results(root / 'run.json', scorer=fake_scorer)
    assert len(summary['results']) == 2
    assert [r['layer'] for r in summary['results']] == ['pre_llm', 1]
    archive = bundle_results(root / 'run.json')
    assert archive.exists()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        assert 'configs/pre_llm_top_0008/selection.npy' in names
        assert 'configs/layer_01_top_0008/predictions.jsonl' in names


def test_notebook_matches_builder():
    from scripts.build_internvl_cdpruner_notebook import make_notebook

    nb = json.loads(Path('notebooks/kaggle_internvl_cdpruner_benchmark.ipynb').read_text(encoding='utf-8'))
    assert nb == make_notebook()
    cell2 = ''.join(nb['cells'][2]['source'])
    assert "['pre_llm', 8, 15, 16, 17]" in cell2
    assert 'RELEVANCE_SIGN = -1' in cell2
