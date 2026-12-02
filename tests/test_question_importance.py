import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

pytest.importorskip('scipy')

from smolvlm_attention.question_importance.evaluation import metrics
from smolvlm_attention.question_importance.data import artifact, open_artifact
from smolvlm_attention.question_importance.downstream import select_raters
from smolvlm_attention.question_importance.methods import Scoring
from smolvlm_attention.question_importance.reference import measure
from smolvlm_attention.question_importance.runtime import Runtime
from smolvlm_attention.posprune_ablation.decoder import generate
from smolvlm_inference.text import CachedBatchCollator
from test_smolvlm_model import fixture


def test_kaggle_artifact_discovery_reads_extracted_and_zipped_inputs(tmp_path):
    inputs, work = tmp_path / 'input', tmp_path / 'working'
    dataset = inputs / 'datasets' / 'team' / 'results'
    reference = dataset / 'extracted' / 'reference'
    reference.mkdir(parents=True)
    manifest = json.dumps(dict(version=1, stage='reference', rows=[dict(eval_id=4)]))
    results = json.dumps([dict(eval_id=4)])
    (reference / 'manifest.json').write_text(manifest, encoding='utf-8')
    (reference / 'results.json').write_text(results, encoding='utf-8')
    with ZipFile(dataset / 'reference.zip', 'w') as archive:
        archive.writestr('manifest.json', manifest)
        archive.writestr('results.json', results)

    for path in (None, dataset, reference, dataset / 'extracted' / 'reference.zip'):
        found = open_artifact(path, 'reference', work=work, input_root=inputs)
        assert found == reference
    imported = open_artifact(dataset / 'reference.zip', 'reference', work=work)
    assert artifact(imported, 'reference') == artifact(reference, 'reference')

    other = dataset / 'second'
    other.mkdir()
    (other / 'manifest.json').write_text(manifest, encoding='utf-8')
    (other / 'results.json').write_text(results, encoding='utf-8')
    with pytest.raises(ValueError, match='Multiple reference artifacts'):
        open_artifact(None, 'reference', work=work, input_root=inputs)
    assert open_artifact(reference, 'reference', work=work) == reference


def test_reference_matches_serial_ablation_and_masked_key_has_no_effect():
    model, batch, row = fixture()
    runtime = Runtime.__new__(Runtime)
    runtime.device = torch.device('cpu')
    runtime.model, runtime.text = model, model.native.model.text_model
    runtime.processor, runtime.tokenizer = model.processor, model.processor.tokenizer
    runtime.features = lambda _: batch['visual_features']
    runtime.collator = CachedBatchCollator(model.processor, image_seq_len=4, max_length=512, max_new_tokens=0)
    example = runtime.prepare(row, with_answer=True)
    assert example.ids[0, :example.prompt_length].tolist() == batch['input_ids'][0].tolist()
    assert ''.join(token['text'] for token in example.tokens) == row['question']

    serial = measure(runtime, example, ['key_mask', 'zero_embedding'], 1)
    batched = measure(runtime, example, ['key_mask', 'zero_embedding'], 4)
    for name, result in serial['ablations'].items():
        np.testing.assert_allclose(result['scores'], batched['ablations'][name]['scores'], atol=1e-6)

    position = example.question[0]
    mask = torch.ones_like(example.ids)
    mask[0, position] = 0
    changed = example.embeddings.clone()
    changed[0, position] = torch.randn_like(changed[0, position]) * 10
    torch.testing.assert_close(runtime.loss(example, key_mask=mask), runtime.loss(example, changed, key_mask=mask))

    scoring = Scoring(runtime, example)
    incoming, final = scoring.textual
    with torch.no_grad():
        attentions = runtime.text(inputs_embeds=example.embeddings[:, :example.prompt_length],
                                  output_attentions=True, use_cache=False).attentions
    for layer, native in enumerate(attentions, start=1):
        mean = native[0].mean(0)
        q = example.question
        np.testing.assert_allclose(final[layer], mean[-1, q].tolist(), atol=1e-8)
        assert incoming[layer][-1] is None
        np.testing.assert_allclose(incoming[layer][:-1], [mean[q[i+1:], token].mean().item()
                                                         for i, token in enumerate(q[:-1])], atol=1e-8)
    assert scoring.gradient.shape == scoring.question_embeddings.shape
    assert torch.isfinite(scoring.gradient).all()


def test_top_k_budget_is_based_on_full_question_and_metrics_handle_ties():
    result = metrics([3, 2, 2, 0], [2, 3, 1, -1], [20, 50], question_size=5)
    assert result['k_20'] == 1
    assert result['k_50'] == 3
    assert result['overlap_20'] == 0
    assert result['overlap_50'] == 1
    assert 0 < result['spearman'] < 1
    assert 0 < result['ndcg_20'] < 1
    undefined = metrics([1, 1], [-1, -1], [50])
    assert undefined['spearman'] is None
    assert undefined['ndcg_50'] is None


def test_adaptive_raters_cover_the_cutoff_and_preserve_tie_order():
    assert select_raters([.1, .3, .4, .2], .84) == [2, 1, 3]
    assert select_raters([.7, .1, .1, .1], .84) == [0, 1, 2]
    assert select_raters([0, 0, 0], .5) == [0, 1]


def test_custom_rater_attention_controls_native_visual_compaction():
    model, batch, _ = fixture()
    inputs = {key: batch[key] for key in ('input_ids', 'attention_mask', 'visual_features')}

    def prefer_last_visual(module, kwargs, valid, last, visual):
        return torch.arange(visual.shape[1], device=visual.device)[None].float()

    tokens, _, details = generate(model, inputs, dict(max_new_tokens=2, min_new_tokens=2, num_beams=1, do_sample=False),
                                  1, method='raw', count=2, attention_scorer=prefer_last_visual)
    assert tokens.shape == (1, 2)
    assert details[0]['picks'] == [model.visual_token_len-1, model.visual_token_len-2]
