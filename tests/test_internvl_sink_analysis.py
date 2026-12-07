"""Unit tests for internvl_sink_analysis (arXiv:2503.03321 Fig. 3 pipeline)."""
import types
import numpy as np
import pytest
import torch
from torch import nn

from internvl_sink_analysis.config import validate_options
from internvl_sink_analysis.masking import PerLayerSinkMasker
from internvl_sink_analysis.observer import CalibrationObserver, SinkMetricsObserver
from internvl_sink_analysis.plotting import (
    plot_fig3a_scatter,
    plot_fig3b_performance,
    plot_fig3c_contribution,
    plot_fig3d_attention_maps,
)
from internvl_sink_analysis.sampling import stratified_subset
from internvl_sink_analysis.sink_detection import (
    compute_sink_scores,
    detect_sink_dimensions,
    sample_matched_random,
    select_sink_tokens,
)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    return q, k


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    b, h, t, d = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


class _DummyRotary(nn.Module):
    def forward(self, x, seq_len=None):
        t = seq_len or x.shape[-2]
        return torch.ones(1, t, x.shape[-1]), torch.zeros(1, t, x.shape[-1])


class _DummyAttention(nn.Module):
    def __init__(self, hidden_size=16, n_heads=4, n_kv_heads=2):
        super().__init__()
        self.num_key_value_heads = n_kv_heads
        self.num_key_value_groups = n_heads // n_kv_heads
        self.head_dim = hidden_size // n_heads
        self.max_position_embeddings = 64
        self.wqkv = nn.Linear(hidden_size, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rotary_emb = _DummyRotary()
        self.last_probs = None

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, **kwargs):
        b, t, _ = hidden_states.shape
        packed = self.wqkv(hidden_states)
        g, d, h = self.num_key_value_groups, self.head_dim, self.num_key_value_heads
        v_packed = packed.view(b, t, h, g + 2, d)
        q = v_packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k = repeat_kv(v_packed[..., -2, :].transpose(1, 2), g)
        v = repeat_kv(v_packed[..., -1, :].transpose(1, 2), g)
        if past_key_value is not None:
            past_len = past_key_value.get_seq_length(0) if hasattr(past_key_value, "get_seq_length") else past_key_value[0].shape[-2]
            k = torch.cat([torch.zeros(b, h * g, past_len, d), k], dim=-2)
            v = torch.cat([torch.zeros(b, h * g, past_len, d), v], dim=-2)
        scores = (q @ k.transpose(-2, -1)) * (d ** -0.5)
        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :t, : k.shape[-2]]
        probs = torch.softmax(scores, dim=-1)
        self.last_probs = probs.detach()
        out = (probs @ v).transpose(1, 2).reshape(b, t, h * g * d)
        return self.wo(out), None, past_key_value


class _DummyLayer(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.attention = _DummyAttention(hidden_size=hidden_size)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None):
        attn_out, _, pkv = self.attention(
            hidden_states, attention_mask=attention_mask, position_ids=position_ids, past_key_value=past_key_value
        )
        return (hidden_states + attn_out,)


class _DummyModel(nn.Module):
    def __init__(self, n_layers=2, hidden_size=16):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden_size, bos_token_id=1)
        self.model = types.SimpleNamespace(layers=nn.ModuleList([_DummyLayer(hidden_size) for _ in range(n_layers)]))

    def forward(self, inputs_embeds, attention_mask=None, position_ids=None, use_cache=False):
        h = inputs_embeds
        b, t, _ = h.shape
        causal = torch.triu(torch.full((t, t), float("-inf")), diagonal=1)[None, None]
        if attention_mask is not None:
            pad = torch.zeros((b, 1, 1, t)).masked_fill(~attention_mask.bool()[:, None, None, :], float("-inf"))
            mask_4d = causal + pad
        else:
            mask_4d = causal.expand(b, 1, t, t)
        for layer in self.model.layers:
            h = layer(h, attention_mask=mask_4d, position_ids=position_ids)[0]
        return types.SimpleNamespace(hidden_states=h)


def test_validate_options():
    opts = validate_options(sample_count=500, tau=20.0, fallback_min_k=4, max_sink_ratio=0.15, batch_size=4, max_workers=1)
    assert opts["sample_count"] == 500
    assert opts["tau"] == 20.0
    assert opts["max_workers"] == 1
    with pytest.raises(ValueError):
        validate_options(tau=-1)
    with pytest.raises(ValueError):
        validate_options(max_sink_ratio=0)
    with pytest.raises(ValueError):
        validate_options(max_workers=3)


def test_seed_resume_state(tmp_path):
    from internvl_sink_analysis.runtime import seed_resume_state

    src = tmp_path / "prev"
    dst = tmp_path / "curr"
    (src / "shard_0").mkdir(parents=True)
    (src / "shared_models" / "m1").mkdir(parents=True)
    (src / "calibration.json").write_text('{"sink_dims":{}}', encoding="utf-8")
    (src / "shard_0" / "metrics.npz").write_bytes(b"npz")
    (src / "shared_models" / "m1" / "manifest.json").write_text("{}", encoding="utf-8")

    copied = seed_resume_state(src, dst)
    assert "calibration.json" in copied
    assert "shared_models" in copied
    assert "shard_0/metrics.npz" in copied
    assert (dst / "calibration.json").is_file()
    assert (dst / "shard_0" / "metrics.npz").is_file()
    assert (dst / "shared_models" / "m1" / "manifest.json").is_file()


def test_stratified_subset_preserves_distribution():
    rows = []
    for i in range(100):
        q = "What are the important objects?" if i < 70 else "Predict the ego vehicle action."
        rows.append({"sample_id": f"s_{i:03d}", "question": q})
    sub = stratified_subset(rows, 20, seed=42)
    assert len(sub) == 20
    n_type_a = sum(1 for r in sub if r["question"].startswith("What are"))
    assert n_type_a == 14
    assert stratified_subset(rows, 20, seed=42) == sub
    assert len(stratified_subset(rows, None)) == 100


def test_sink_detection_threshold_fallback_and_cap():
    dims = detect_sink_dimensions([1.0, 2.0, 50.0, 1.5, 35.0], [0.5, 0.5, 10.0, 0.5, 8.0], top_dims=4, min_ratio=5.0)
    assert dims == [2, 4]

    h = torch.tensor([[1.0, 0.0, -25.0, 0.0, 5.0], [1.0, 0.0, 2.0, 0.0, -3.0]])
    scores = compute_sink_scores(h, dims)
    assert torch.allclose(scores, torch.tensor([25.0, 3.0]))

    # Threshold mode
    idx, mode = select_sink_tokens([1.0, 22.0, 3.0, 25.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0], tau=20.0, fallback_min_k=2, max_ratio=0.5)
    assert mode == "threshold" and idx == [1, 3]

    # Fallback mode (0 tokens >= tau)
    idx_fb, mode_fb = select_sink_tokens([1.0, 5.0, 3.0, 9.0, 2.0], tau=20.0, fallback_min_k=2, max_ratio=0.5)
    assert mode_fb == "fallback_topk" and idx_fb == [1, 3]

    # Cap mode (too many >= tau)
    idx_cap, mode_cap = select_sink_tokens([25.0, 30.0, 21.0, 28.0, 22.0], tau=20.0, fallback_min_k=2, max_ratio=0.4)
    assert mode_cap == "capped_topk" and idx_cap == [1, 3]

    # Matched random determinism and disjointness
    r1 = sample_matched_random(10, [1, 3], "sample_0", 0, seed=42)
    r2 = sample_matched_random(10, [1, 3], "sample_0", 0, seed=42)
    assert r1 == r2 and len(r1) == 2 and not (set(r1) & {1, 3})


def test_calibration_and_metrics_observers():
    torch.manual_seed(0)
    model = _DummyModel(n_layers=2, hidden_size=16)
    embeds = torch.randn(2, 10, 16)
    embeds[:, 2, 7] = 45.0  # Inject massive activation at dim 7 on visual token 2
    batch = {"inputs_embeds": embeds, "attention_mask": torch.ones(2, 10, dtype=torch.long)}
    img_pos = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]

    with CalibrationObserver(model, batch, img_pos) as cal:
        model(**batch)
    dims, stats = cal.finalize_sink_dims(top_dims=2, min_ratio=2.0)
    assert 7 in dims[0]

    with SinkMetricsObserver(model, batch, [[9], [9]], img_pos, dims, visual_chunk=2) as obs:
        model(**batch)
    assert obs.sink_scores.shape == (2, 2, 5)
    assert obs.attn_weights.shape == (2, 2, 5)
    assert obs.attn_contributions.shape == (2, 2, 5)
    assert torch.isfinite(obs.attn_contributions).all()
    assert (obs.attn_weights.sum(dim=-1) <= 1.0 + 1e-5).all()


def test_per_layer_sink_masker_prefill_and_decode():
    torch.manual_seed(0)
    model = _DummyModel(n_layers=2, hidden_size=16)
    rows = [{"sample_id": "s0"}, {"sample_id": "s1"}]
    img_pos = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]
    sink_dims = {0: [7], 1: [7]}

    embeds = torch.randn(2, 8, 16)
    embeds[:, 2, 7] = 50.0  # visual token index 1 (seq pos 2) is sink
    attn_mask = torch.ones(2, 8, dtype=torch.long)

    with PerLayerSinkMasker(model, rows, img_pos, sink_dims, mode="mask_sink", tau=20.0) as masker:
        # Prefill step (q_len=8)
        model(embeds, attention_mask=attn_mask)
        assert torch.allclose(model.model.layers[0].attention.last_probs[:, :, -1, 2], torch.zeros(2, 4))
        assert masker.mode_counts["threshold"] >= 2

        # Decode step (q_len=1, attention_mask=None, both DynamicCache-like and tuple KV cache)
        dummy_pkv = types.SimpleNamespace(get_seq_length=lambda idx: 8)
        step_hidden = torch.randn(2, 1, 16)
        model.model.layers[0].attention(step_hidden, attention_mask=None, past_key_value=dummy_pkv)
        assert torch.allclose(model.model.layers[0].attention.last_probs[:, :, 0, 2], torch.zeros(2, 4))

        tuple_pkv = (torch.zeros(2, 2, 8, 4), torch.zeros(2, 2, 8, 4))
        model.model.layers[0].attention(step_hidden, attention_mask=None, past_key_value=tuple_pkv)
        assert torch.allclose(model.model.layers[0].attention.last_probs[:, :, 0, 2], torch.zeros(2, 4))


def test_padded_positions_helpers():
    from internvl_sink_analysis.worker import _padded_image_positions, _padded_queries

    rows = [
        {"prompt_length": 10, "image_positions": [2, 3], "query_position": 9},
        {"prompt_length": 7, "image_positions": [1, 2], "query_position": 6},
    ]
    assert _padded_image_positions(rows, 10) == [[2, 3], [4, 5]]
    assert _padded_queries(rows, 10) == [[9], [9]]


def test_plotting_outputs(tmp_path):
    plot_fig3a_scatter(np.array([1.0, 5.0, 25.0, 30.0]), np.array([0.01, 0.02, 0.25, 0.30]), tau=20.0, output_dir=tmp_path)
    plot_fig3b_performance(
        {
            "baseline": {"BLEU-1": 0.6, "BLEU-4": 0.3, "CIDEr": 1.2},
            "mask_sink": {"BLEU-1": 0.59, "BLEU-4": 0.29, "CIDEr": 1.18},
            "mask_random": {"BLEU-1": 0.45, "BLEU-4": 0.18, "CIDEr": 0.8},
        },
        output_dir=tmp_path,
    )
    plot_fig3c_contribution([0.5, 0.6], [0.05, 0.06], [0.2, 0.25], [0.03, 0.04], layer_ids=[0, 1], output_dir=tmp_path)
    plot_fig3d_attention_maps(np.random.rand(1536), [10, 300, 900], output_dir=tmp_path)

    for stem in ("fig3a_scatter", "fig3b_performance", "fig3c_contribution", "fig3d_attention_maps"):
        assert (tmp_path / f"{stem}.png").is_file()
        assert (tmp_path / f"{stem}.pdf").is_file()


def test_notebook_builder():
    import internvl_sink_analysis.runtime
    import internvl_sink_analysis.worker
    from scripts.build_internvl_sink_fig3_notebook import make_notebook
    nb = make_notebook()
    assert len(nb["cells"]) == 5
