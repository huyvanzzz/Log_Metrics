"""Small CPU checks using the same Llama decoder and grouped-query attention as DriveMM."""
import pytest

torch = pytest.importorskip('torch')
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from . import STAGE_KEEP
from .engine import _causal_mask, decode, generate, prefill, question_attention
from .prompt import Prompt, layout
from .selection import stage1, stage2


@pytest.fixture(scope='module')
def tiny():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2280)
        model = LlamaForCausalLM(LlamaConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=18, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=64, _attn_implementation='sdpa',
        )).eval()
        yield model
    torch.set_num_threads(previous)


def fused_batch():
    # One frame, two different questions and a newline after every image block.
    gen = torch.Generator().manual_seed(218)
    features = torch.randn(4, 64, 32, generator=gen)
    rows = [Prompt([2, -200, 3, -200, 4, -200, 5, -200] + [8] * n + [9], list(range(8, 8+n)))
            for n in (2, 5, 3, 6)]
    hidden = torch.randn(len(rows), len(rows[-1].ids) + 4*64, 32, generator=gen)
    valid = torch.ones(hidden.shape[:2], dtype=torch.bool)
    for i, row in enumerate(rows):
        valid[i, :len(rows[-1].ids) - len(row.ids)] = False
    state = layout(rows, hidden, valid, 64)
    for i in range(len(rows)):
        state.hidden[i, state.image[i] >= 0] = features.flatten(0, 1)
    return state, features


def test_budgets_and_choices_per_question():
    assert STAGE_KEEP['mvpruner_90'] == 0.169
    r = STAGE_KEEP['mvpruner_95']
    assert (r + r*r) / 2 == pytest.approx(0.05)
    visual = torch.eye(8).expand(4, -1, -1)
    questions = torch.eye(8)[[2, 5]][:, None, :]
    keep, counts = stage1(visual, questions, torch.ones(2, 1, dtype=torch.bool), 0.169)
    assert counts.tolist() == [[1]*4]*2
    assert keep.view(2, 4, 8).long().argmax(-1).tolist() == [[2]*4, [5]*4]


@pytest.mark.parametrize('config', STAGE_KEEP)
def test_four_real_sized_views_with_equal_importance(config):
    # Four identical views give uniform diversity. Compare to per-view floors, not rounded global budgets.
    r = STAGE_KEEP[config]
    g = torch.Generator().manual_seed(123)
    features = torch.randn(729, 8, generator=g).expand(4, -1, -1)
    selected, counts = stage1(features, features[:1, :2], torch.ones(1, 2, dtype=torch.bool), r)
    expected = int(729 * r)
    assert counts.tolist() == [[expected] * 4]
    ids = selected.nonzero()[:, 1][None, :]
    keep, counts = stage2(torch.ones_like(ids).float(), ids, 729, r)
    assert counts.tolist() == [[int(expected * r)] * 4]
    assert int(keep.sum()) == 4 * int(expected * r)


def test_projected_features_and_generation(tiny, monkeypatch):
    from drivemm_baseline.prompt import IMAGE_TOKEN_INDEX

    def prepare(ids, positions, mask, past, labels, images, modalities, image_sizes):
        assert len(images) == 8 and len(modalities) == 2
        fused = []
        for i, row in enumerate(ids):
            pieces = []
            view = 0
            for token in row[mask[i].bool()]:
                if token == IMAGE_TOKEN_INDEX:
                    pieces.extend((images[4*i+view], torch.ones(1, 32)))
                    view += 1
                else:
                    pieces.append(tiny.get_input_embeddings()(token[None]))
            fused.append(torch.cat(pieces))
        length = max(len(seq) for seq in fused)
        padded = torch.zeros(len(fused), length, 32)
        valid = torch.zeros(len(fused), length, dtype=torch.long)
        for i, seq in enumerate(fused):
            padded[i, -len(seq):] = seq
            valid[i, -len(seq):] = 1
        return None, None, valid, past, padded, labels

    monkeypatch.setattr(tiny, 'prepare_inputs_labels_for_multimodal', prepare, raising=False)
    prompts = [Prompt([IMAGE_TOKEN_INDEX] * 4 + [3, 4, 5], [4, 5]),
               Prompt([1, 2] + [IMAGE_TOKEN_INDEX] * 4 + [6, 7, 8, 9], [6, 7])]
    _, features = fused_batch()
    result = generate(tiny, prompts, features, STAGE_KEEP['mvpruner_90'], 3)
    assert len(result) == 2
    for tokens, stopped, quotas in result:
        assert len(tokens) == 3 and not stopped  # Tiny vocab cannot emit the pinned DriveMM EOS ids.
        assert len(quotas) == 2 and all(len(counts) == 4 for counts in quotas)


def test_stage2_dynamic_budgets_and_ids():
    camera = torch.tensor([[-1] + list(range(4 * 100)) + [-1]])
    scores = (camera // 100).float() + 1
    keep, counts = stage2(scores, camera, 100, 0.169)
    assert counts[0, 3] > counts[0, 0] >= 1
    assert not keep[0, 0] and not keep[0, -1]
    for view in range(4):
        ids = camera[keep & (camera // 100 == view)]
        assert ids.tolist() == list(range(100 * view, 100 * view + counts[0, view].item()))


def test_preserve_text_newlines_and_positions():
    state, _ = fused_batch()
    keep = (state.image >= 0) & (state.image % 64 == 0)
    after = state.compact(keep)
    for i in range(4):
        for view in range(4):
            patch = int((state.image[i] == view * 64).nonzero()[0, 0])
            assert state.image[i, patch + 64] == -1
            assert state.pos[i, patch + 64] in after.pos[i]
        expected = state.valid[i] & ((state.image[i] < 0) | keep[i])
        assert torch.equal(after.pos[i, after.valid[i]], state.pos[i, expected])
        assert torch.equal(after.hidden[i, after.question[i]], state.hidden[i, state.question[i]])


@torch.inference_mode()
def test_question_scores_match_eager_attention(tiny):
    from transformers.models.llama.modeling_llama import LlamaAttention

    state, _ = fused_batch()
    layer = tiny.model.layers[15]
    rotary = tiny.model.rotary_emb(state.hidden, state.pos)
    bias = _causal_mask(state.valid, state.hidden.dtype)
    cache = DynamicCache()
    eager = LlamaAttention(tiny.config, layer_idx=15).eval()
    eager.load_state_dict(layer.self_attn.state_dict())
    _, reference, _ = eager(layer.input_layernorm(state.hidden), attention_mask=bias, position_embeddings=rotary,
                            past_key_value=cache, output_attentions=True)
    scores = question_attention(layer, state, rotary, cache.key_cache[15], chunk=2)
    for i, row in enumerate(reference):
        expected = row.mean(0)[state.question[i]].mean(0)
        torch.testing.assert_close(scores[i], expected, atol=2e-7, rtol=1e-5)


@torch.inference_mode()
def test_unpruned_matches_llama_with_decode(tiny):
    state, frame = fused_batch()
    hidden, valid, pos = state.hidden, state.valid, state.pos
    logits, context, _ = prefill(tiny, state, frame, None)
    for step in range(3):
        expected = tiny(inputs_embeds=hidden, attention_mask=valid, position_ids=pos, use_cache=False).logits[:, -1]
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
        token = expected.argmax(-1)
        hidden = torch.cat((hidden, tiny.get_input_embeddings()(token[:, None])), dim=1)
        valid = torch.cat((valid, valid.new_ones((len(valid), 1))), dim=1)
        pos = torch.cat((pos, pos[:, -1:] + 1), dim=1)
        logits = decode(tiny, token, context)


@pytest.mark.parametrize('ratio', STAGE_KEEP.values(), ids=STAGE_KEEP)
@torch.inference_mode()
def test_cached_batch_matches_individual_recomputation(tiny, ratio):
    state, frame = fused_batch()
    logits, context, budgets = prefill(tiny, state, frame, ratio)
    assert context.cache.get_seq_length(15) > context.cache.get_seq_length(16)
    steps = [logits]
    for _ in range(2):
        steps.append(decode(tiny, steps[-1].argmax(-1), context))
    for row, counts in enumerate(budgets):
        hidden = state.hidden[row:row+1, state.valid[row]]
        image = state.image[row:row+1, state.valid[row]]
        question = state.question[row:row+1, state.valid[row]]
        assert all(1 <= b <= a <= 64 for a, b in zip(*counts, strict=True))
        for step_logits in steps:
            valid = torch.ones_like(image, dtype=torch.bool)
            single = type(state)(hidden, valid, valid.long().cumsum(1)-1, image, question)
            oracle, _, chosen = prefill(tiny, single, frame, ratio)
            assert chosen == [counts]
            torch.testing.assert_close(step_logits[row], oracle[0], rtol=1e-4, atol=1e-5)
            token = oracle.argmax(-1)
            hidden = torch.cat((hidden, tiny.get_input_embeddings()(token[:, None])), dim=1)
            image = torch.cat((image, image.new_full((1, 1), -1)), dim=1)
            question = torch.cat((question, question.new_zeros((1, 1))), dim=1)
