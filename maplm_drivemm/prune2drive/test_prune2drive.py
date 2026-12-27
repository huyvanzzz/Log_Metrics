"""Unit tests for maplm_drivemm.prune2drive (CPU-only tests + optional torch T-FPS/engine tests)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from . import (
    ALPHA,
    DEFAULT_VIEW_IMPORTANCE,
    NUM_VIEWS,
    OPT_SAMPLES,
    OPT_SAMPLES_PER_TASK,
    PATCHES_PER_VIEW,
    PENALTY_WEIGHT,
    RETENTION_RATIO,
    TASK_ORDER,
    TOTAL_VISUAL_TOKENS,
)
from .analysis import analyze_trials, compute_pareto_frontier, select_best_objective
from .entropy import EntropyCache, compute_frame_entropy_sums, compute_normalized_entropy, compute_view_entropy_sum
from .evaluator import MANDATORY_LOG_FIELDS, append_trial_log, build_trial_record, read_trial_logs, score_predictions
from .fusion import allocate_view_tokens, budget_for_ratio, token_plan, compute_fastv_r, compute_objective, compute_view_token_counts, normalize_entropy
from .sampling import load_manifest, load_raw_qa_pool, sample_balanced_diverse_qa, save_manifest
from .tpe import build_search_space, params_to_view_importance


def test_fusion_exact_prune2drive_no_view_normalization():
    entropy_sum = [2.0, 4.0, 2.0, 2.0]  # sum = 10 -> [0.2, 0.4, 0.2, 0.2]
    view_imp = [0.8, 0.5, 0.3, 0.4]     # sum = 2.0 (intentionally NOT normalized)
    fastv_r = compute_fastv_r(entropy_sum, view_imp, alpha=ALPHA, retention_ratio=RETENTION_RATIO)
    expected_fused = [0.5 * e + 0.5 * w for e, w in zip([0.2, 0.4, 0.2, 0.2], view_imp)]
    expected_r = [f * 0.1 * 4 for f in expected_fused]
    assert fastv_r == pytest.approx(expected_r)

    # Default [0.25, 0.25, 0.25, 0.25] with uniform entropy gives exactly 0.1 per view (90% pruning)
    uniform_r = compute_fastv_r([1.0, 1.0, 1.0, 1.0], DEFAULT_VIEW_IMPORTANCE)
    assert uniform_r == pytest.approx([0.1, 0.1, 0.1, 0.1])
    assert compute_view_token_counts(uniform_r, PATCHES_PER_VIEW) == [72, 72, 72, 72]


def test_normalize_entropy_zero_fallback():
    assert normalize_entropy([0.0, 0.0, 0.0, 0.0]) == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_objective_no_scaling_and_bounds():
    res = compute_objective(0.80, [0.25, 0.25, 0.25, 0.25])
    assert res['sum_view_importance'] == pytest.approx(1.0)
    assert res['penalty'] == pytest.approx(PENALTY_WEIGHT * 1.0)
    assert res['objective'] == pytest.approx(0.80 - 0.05)

    res2 = compute_objective(0.75, [1.0, 0.5, 0.2, 0.3])
    assert res2['sum_view_importance'] == pytest.approx(2.0)
    assert res2['penalty'] == pytest.approx(0.10)
    assert res2['objective'] == pytest.approx(0.65)

    with pytest.raises(ValueError):
        compute_objective(80.0, [0.25, 0.25, 0.25, 0.25])  # Accuracy must be in [0, 1], not %


def test_dbscan_entropy_and_cache(tmp_path: Path):
    assert compute_normalized_entropy([0, 0, 0, 0]) == 0.0
    assert compute_normalized_entropy([0, 1, 2, 3]) == pytest.approx(1.0)
    assert 0.0 < compute_normalized_entropy([0, 0, 0, 1]) < 1.0

    # Identical tokens -> 1 cluster per patch -> entropy_sum = 0.0
    identical = np.ones((PATCHES_PER_VIEW, 8), dtype=np.float32)
    assert compute_view_entropy_sum(identical, eps=0.25) == 0.0

    # Random Gaussian vectors in higher dim -> multiple clusters -> positive entropy_sum
    rng = np.random.default_rng(42)
    diverse = rng.standard_normal((NUM_VIEWS, PATCHES_PER_VIEW, 16)).astype(np.float32)
    entropies = compute_frame_entropy_sums(diverse, eps=0.25)
    assert len(entropies) == NUM_VIEWS
    assert all(0.0 < e <= 9.0 for e in entropies)

    cache = EntropyCache(['FR0001', 'FR0002'], np.array([entropies, entropies], dtype=np.float32), {'eps': 0.25})
    cache.save(tmp_path / 'ent_cache')
    loaded = EntropyCache.load(tmp_path / 'ent_cache')
    assert loaded.get('FR0001') == pytest.approx(entropies, rel=1e-6)


def _make_synthetic_train_json(path: Path, num_scenes: int = 300, frames_per_scene: int = 2) -> Path:
    rows = []
    idx = 0
    for s in range(num_scenes):
        for f in range(frames_per_scene):
            fid = f'FR{idx:05d}'
            idx += 1
            rows.append({
                'frame_id': fid,
                'scene_id': f'SC{s:04d}',
                'images': [
                    f'data/train/images/{fid}/photo_forward.jpg',
                    f'data/train/images/{fid}/photo_lef_back.jpg',
                    f'data/train/images/{fid}/photo_rig_back.jpg',
                    f'data/train/images/{fid}/point_cloud_bev.jpg',
                ],
                'conversations': [
                    {
                        'question_type': 'LAN',
                        'question': f'How many lanes are visible (template {idx % 3})?',
                        'options': ['1', '2', '3', '4'],
                        'answer': idx % 4,
                    },
                    {
                        'question_type': 'SCN',
                        'question': f'What is the road scene (template {idx % 2})?',
                        'options': ['Urban', 'Highway', 'Suburban'],
                        'answer': idx % 3,
                    },
                    {
                        'question_type': 'QLT',
                        'question': 'What is the point cloud quality?',
                        'options': ['Good', 'Medium', 'Poor'],
                        'answer': idx % 3,
                    },
                    {
                        'question_type': 'INT',
                        'question': 'Is there an intersection ahead?',
                        'options': ['Yes', 'No'],
                        'answer': idx % 2,
                    },
                ],
            })
    path.write_text(json.dumps(rows), encoding='utf-8')
    return path


def test_500_qa_balanced_scene_diverse_sampling_and_manifest(tmp_path: Path):
    ann = _make_synthetic_train_json(tmp_path / 'train.json', num_scenes=300, frames_per_scene=2)
    pool, meta = load_raw_qa_pool(ann, 'train', verify_known_sha=False)
    assert len(pool) == 300 * 2 * 4

    sampled_a = sample_balanced_diverse_qa(pool, per_task=OPT_SAMPLES_PER_TASK, seed=42)
    sampled_b = sample_balanced_diverse_qa(pool, per_task=OPT_SAMPLES_PER_TASK, seed=42)
    assert [s.sample_id for s in sampled_a] == [s.sample_id for s in sampled_b]
    assert len(sampled_a) == OPT_SAMPLES

    # Exact 125 per task
    for task in TASK_ORDER:
        assert sum(s.question_type == task for s in sampled_a) == OPT_SAMPLES_PER_TASK

    # All 300 unique scenes must be covered before any scene repeats!
    unique_scenes = {s.scene_id for s in sampled_a}
    assert len(unique_scenes) == 300

    # All 500 QAs should come from 500 unique frames (since 600 frames exist)
    unique_frames = {s.frame_id for s in sampled_a}
    assert len(unique_frames) == 500

    manifest_path = tmp_path / 'opt_500_manifest.json'
    save_manifest(manifest_path, sampled_a, meta)
    reloaded, payload = load_manifest(manifest_path)
    assert len(reloaded) == OPT_SAMPLES
    assert payload['summary']['unique_scenes'] == 300
    assert payload['summary']['per_task_counts'] == {t: 125 for t in TASK_ORDER}


def test_logging_scoring_and_pareto_analysis(tmp_path: Path):
    ann = _make_synthetic_train_json(tmp_path / 'train.json', num_scenes=4, frames_per_scene=1)
    pool, _ = load_raw_qa_pool(ann, 'train', verify_known_sha=False)
    # Predict exact ground-truth option text for every sample
    preds = [s.options[s.answer] for s in pool]
    acc, task_acc, _ = score_predictions(pool, preds)
    assert acc == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in task_acc.values())

    log_path = tmp_path / 'trials.jsonl'
    trial_specs = [
        (0, [0.25, 0.25, 0.25, 0.25], 0.70, [73, 73, 73, 73]),   # pruning ~0.8998 (in 89-91%)
        (1, [0.40, 0.20, 0.20, 0.20], 0.75, [90, 65, 65, 65]),   # pruning ~0.9023 (in 89-91%), higher acc & obj
        (2, [0.90, 0.90, 0.90, 0.90], 0.78, [200, 200, 200, 200]),  # pruning ~0.7256, heavy penalty 0.18 -> obj 0.60
        (3, [0.15, 0.15, 0.15, 0.15], 0.68, [55, 55, 55, 55]),   # pruning ~0.9246 (Pareto point)
    ]
    for tid, w, a, counts in trial_specs:
        rec = build_trial_record(
            trial_id=tid,
            view_importance=w,
            accuracy=a,
            task_accuracy={t: a for t in TASK_ORDER},
            retained_counts_per_qa=[counts] * 10,
            elapsed_time=12.5,
            extra={'stage': 'tpe'},
        )
        for field in MANDATORY_LOG_FIELDS:
            assert field in rec
        assert rec['actual_pruning_ratio'] == pytest.approx(1.0 - sum(counts) / TOTAL_VISUAL_TOKENS)
        append_trial_log(log_path, rec)

    loaded = read_trial_logs(log_path)
    assert len(loaded) == 4
    assert select_best_objective(loaded)['trial_id'] == 1

    frontier = compute_pareto_frontier(loaded)
    # Trial 0 (acc 0.70, prune 0.8998) is dominated by Trial 1 (acc 0.75, prune 0.9023)
    assert [r['trial_id'] for r in frontier] == [2, 1, 3]

    summary = analyze_trials(log_path, tmp_path / 'out')
    assert summary['selected_view_importance'] == [0.40, 0.20, 0.20, 0.20]
    assert (tmp_path / 'out' / 'analysis_summary.json').is_file()
    assert (tmp_path / 'out' / 'trials.csv').is_file()


def test_tpe_search_space_and_unnormalized_extraction():
    space = build_search_space()
    assert set(space.keys()) == {'view_1', 'view_2', 'view_3', 'view_4'}
    for cfg in space.values():
        assert cfg == {'_type': 'uniform', '_value': [0.01, 1.0]}
    assert params_to_view_importance({}) == list(DEFAULT_VIEW_IMPORTANCE)
    assert params_to_view_importance({'view_1': 0.9, 'view_2': 0.8, 'view_3': 0.7, 'view_4': 0.6}) == [0.9, 0.8, 0.7, 0.6]


def test_tfps_and_engine_with_torch():
    torch = pytest.importorskip('torch')
    from transformers import LlamaConfig, LlamaForCausalLM
    from maplm_drivemm.mvpruner.prompt import Prompt, layout
    from .engine import prefill
    from .tfps import farway_point_sampling, select_tfps_mask

    # 3 orthogonal vectors + 2 near-duplicates of vector 0 -> T-FPS with k=3 must pick 3 distinct directions
    v0 = torch.tensor([1.0, 0.0, 0.0])
    v1 = torch.tensor([0.0, 1.0, 0.0])
    v2 = torch.tensor([0.0, 0.0, 1.0])
    states = torch.stack([v0, v0 + 0.01 * v1, v0 + 0.01 * v2, v1, v2], dim=0)
    chosen = farway_point_sampling(states, k=3).tolist()
    assert len(set(chosen)) == 3
    assert 3 in chosen and 4 in chosen

    # End-to-end tiny Llama prefill with fastv_k=3
    torch.manual_seed(42)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=64, _attn_implementation='sdpa',
    )).eval()
    features = torch.randn(4, 16, 32)
    rows = [Prompt([2, -200, 3, -200, 4, -200, 5, -200, 8, 9], [8, 9])]
    hidden = torch.randn(1, len(rows[0].ids) + 4 * 16, 32)
    valid = torch.ones(hidden.shape[:2], dtype=torch.bool)
    state = layout(rows, hidden, valid, 16)
    logits_full, _, counts_full = prefill(model, state, features, fastv_r=None)
    assert counts_full == [[16, 16, 16, 16]]

    state2 = layout(rows, hidden.clone(), valid.clone(), 16)
    logits_pruned, _, counts_pruned = prefill(model, state2, features, fastv_r=[0.25, 0.25, 0.25, 0.25], fastv_k=3)
    assert counts_pruned == [[4, 4, 4, 4]]
    test_state = layout(rows, hidden.clone(), valid.clone(), 16)
    _, decode_state, retained = prefill(model, test_state, features, view_counts=[2, 4, 1, 3], fastv_k=1)
    assert retained == [[2, 4, 1, 3]]
    assert decode_state.cache.get_seq_length(0) == hidden.size(1)
    assert decode_state.cache.get_seq_length(1) == hidden.size(1) - 64 + 10
    assert torch.isfinite(logits_full).all() and torch.isfinite(logits_pruned).all()


def test_search_uses_raw_weights_and_test_uses_fixed_budget():
    assert token_plan([0.9] * 4) == [262] * 4
    assert token_plan([0.25] * 4) == [72] * 4
    assert token_plan([0.01] * 4) == [2] * 4
    assert token_plan([0.1] * 4) != token_plan([0.2] * 4)
    assert budget_for_ratio(0.9) == 207
    assert budget_for_ratio(0.95) == 56
    assert token_plan([0.25] * 4, budget=207) == [52, 52, 52, 51]
    for budget in (207, 56):
        assert token_plan([1, 2, 3, 4], budget=budget) == token_plan([0.1, 0.2, 0.3, 0.4], budget=budget)
        assert sum(token_plan([1, 1, 1, 1], budget=budget, entropy=[1, 4, 0, 2])) == budget
    assert allocate_view_tokens([4, 2, 1, 1], 56) == [28, 14, 7, 7]
    with pytest.raises(ValueError):
        allocate_view_tokens([0] * 4, 56)


def test_seeded_first_token_and_half_precision():
    torch = pytest.importorskip('torch')
    from .tfps import farway_point_sampling

    states = torch.eye(6, dtype=torch.float16)
    assert farway_point_sampling(states, 3).tolist() == [0, 1, 2]
    generator = torch.Generator().manual_seed(42)
    expected = torch.randint(6, (), generator=generator).item()
    chosen = farway_point_sampling(states, 3, generator=generator.manual_seed(42))
    assert chosen[0].item() == expected
    assert len(set(chosen.tolist())) == 3


def test_tpe_warm_start_and_resume(tmp_path):
    pytest.importorskip('nni')
    from .evaluator import DriveMMPrune2DriveRunner
    from .tpe import run_inprocess_tpe

    runner = DriveMMPrune2DriveRunner(None, None, None)

    def evaluate(samples, *, trial_id, view_importance, stage, extra):
        return build_trial_record(
            trial_id=trial_id, view_importance=view_importance, accuracy=0.8,
            task_accuracy={}, retained_counts_per_qa=[token_plan(view_importance)],
            elapsed_time=0, extra={'stage': stage, **extra},
        )

    runner.evaluate = evaluate
    first = run_inprocess_tpe(runner, [], tmp_path, num_trials=24)
    assert first[0]['view_importance'] == [0.9] * 4
    assert first[0]['objective'] == pytest.approx(0.62)
    resumed = run_inprocess_tpe(runner, [], tmp_path, num_trials=100)
    uninterrupted = run_inprocess_tpe(runner, [], tmp_path / 'clean', num_trials=100)
    assert len(resumed) == 100
    assert resumed == uninterrupted
    runner.use_entropy = True
    with pytest.raises(ValueError, match='Incompatible'):
        run_inprocess_tpe(runner, [], tmp_path, num_trials=101)


@pytest.mark.parametrize('stage,ratio,cut,kept', [
    ('tpe', 0.90, 3, 1048),
    ('test', 0.90, 1, 207),
    ('test', 0.95, 1, 56),
])
def test_runner_pruning_stages(monkeypatch, stage, ratio, cut, kept):
    pytest.importorskip('torch')
    from types import SimpleNamespace
    from . import engine, evaluator
    from maplm_drivemm.mvpruner import prompt

    model = SimpleNamespace(model=SimpleNamespace(layers=[None] * 32))
    tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: 'yes')
    runner = evaluator.DriveMMPrune2DriveRunner(model, tokenizer, None, device='cpu')

    def features(sample, *, need_entropy):
        assert not need_entropy
        return None, None

    def generate(model, prompts, features, *, view_counts, fastv_k, **kwargs):
        assert fastv_k == cut
        assert sum(view_counts) == kept
        return [([1], True, view_counts) for _ in prompts]

    monkeypatch.setattr(runner, '_get_frame_features_and_entropy', features)
    monkeypatch.setattr(prompt, 'tokenize', lambda *args: None)
    monkeypatch.setattr(engine, 'generate', generate)
    monkeypatch.setattr(evaluator, 'score_predictions', lambda *args: (0.8, {}, []))
    sample = SimpleNamespace(frame_id='F1', prompt='question')
    record = runner.evaluate([sample], trial_id=0, stage=stage, view_importance=[0.9] * 4, pruning_ratio=ratio)
    assert record['cut_layer'] == cut
    assert record['mean_retained_tokens'] == kept
    assert record['actual_pruning_ratio'] == pytest.approx(1 - kept / 2916)
    assert record['layer_average_pruning_ratio'] == pytest.approx((1 - kept / 2916) * (32 - cut) / 32)
    assert record['objective'] == pytest.approx(0.62 if stage == 'tpe' else 0.8)


def test_search_summary_drives_both_test_budgets(tmp_path, monkeypatch):
    from . import __main__ as cli
    from .evaluator import DriveMMPrune2DriveRunner

    runner = DriveMMPrune2DriveRunner(None, None, None)

    def evaluate(samples, *, trial_id, stage, view_importance, pruning_ratio, save_predictions_path, extra):
        assert stage == 'test'
        assert view_importance == [0.4, 0.2, 0.1, 0.1]
        save_predictions_path.write_text('[]', encoding='utf-8')
        return {'counts': token_plan(view_importance, budget=budget_for_ratio(pruning_ratio))}

    runner.evaluate = evaluate
    monkeypatch.setattr(cli, '_make_runner', lambda *args: runner)
    monkeypatch.setattr(cli, 'resolve_file', lambda *args: None)
    monkeypatch.setattr(cli, 'load_raw_qa_pool', lambda *args: ([], {'annotation_sha256': 'fake'}))
    summary = {'selected_view_importance': [0.4, 0.2, 0.1, 0.1]}
    (tmp_path / 'analysis_summary.json').write_text(json.dumps(summary), encoding='utf-8')
    for level in ('90', '95'):
        cli.main(['test', '--output', str(tmp_path), '--pruning-percent', level])
    for level, expected in [(90, 207), (95, 56)]:
        result = json.loads((tmp_path / f'test_{level}_result.json').read_text(encoding='utf-8'))
        assert sum(result['counts']) == expected
        assert (tmp_path / f'test_{level}_predictions.jsonl').is_file()
