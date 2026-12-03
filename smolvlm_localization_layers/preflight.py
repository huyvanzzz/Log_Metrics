"""Native eager singleton maps and cached replay checks; no perturbations."""
import torch
from smolvlm_attention.generated_runtime import generation_config
from smolvlm_probing.preflight import _answers, _single_prompt, _cached_oracle
from smolvlm_probing.measurement import collect_baseline
from .config import LAYER_INDICES, LAYER_GROUPS


@torch.inference_mode()
def numerical_preflight(model, batch):
    generated = model.generate_from_features(input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],visual_features=batch['visual_features'],
        generation_config=generation_config(model.native,max_new_tokens=4))
    answers, fallback = _answers(model, generated.cpu())
    tokenizer = model.processor.tokenizer
    specials = set(tokenizer.all_special_ids)
    queries = [[[i for i,token in enumerate(answer) if token not in specials]] for answer in answers]
    baseline = collect_baseline(model,batch,answers,target_queries=queries,
        ranking_layers=LAYER_INDICES,layer_groups=LAYER_GROUPS)
    replay = baseline['replay']
    text = replay['text']
    output = text(inputs_embeds=replay['fused'],attention_mask=replay['attention_mask'],
        position_ids=replay['position_ids'],use_cache=False,output_attentions=True,return_dict=True)
    for row in range(len(answers)):
        for axis, layer in enumerate(LAYER_INDICES):
            positions = replay['query_positions'][row, queries[row][0]]
            expected = output.attentions[layer][row,:,positions,:].mean((0,1))[replay['image_positions'][row]].cpu()
            torch.testing.assert_close(expected,baseline['target_maps'][row][0,axis],atol=2e-6,rtol=1e-4)
    single = _single_prompt(batch)
    base_single = collect_baseline(model,single,[answers[0]],ranking_layers=LAYER_INDICES,layer_groups=LAYER_GROUPS)
    _cached_oracle(model,single,answers[0],base_single,LAYER_INDICES)
    return dict(native_attention_parity=True,singleton_target_maps_parity=True,
        cached_decode_attention_parity=True,cached_decode_scoring_parity=True,
        layer_indices=list(LAYER_INDICES),samples=len(answers),fallback_samples=fallback,
        causal_perturbation=False,fallback_policy='regular_A_car_tokens_for_numeric_check_only')
