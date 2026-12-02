"""Real small native decoder with all 384 visual positions and varying budgets."""
import copy

import pytest
import torch


@pytest.mark.parametrize('k',[16,32,384])
def test_physical_budget_positions_and_cached_reference(k):
    from transformers import Idefics3ForConditionalGeneration
    from test_smolvlm_model import tiny_components
    from smolvlm_inference.model import CachedSmolVLM
    from smolvlm_inference.pruning_text import PruningBatchCollator
    from smolvlm_topk_benchmark.generation import (
        fuse_batch,compact_prompt,SharedCausalLM,greedy_config,generate_compacted,
    )
    native,processor=tiny_components()
    cfg=copy.deepcopy(native.config)
    cfg.vision_config.image_size=64
    cfg.text_config.max_position_embeddings=2048
    native=Idefics3ForConditionalGeneration._from_config(
        cfg,attn_implementation={'vision_config':'eager','text_config':'sdpa'})
    model=CachedSmolVLM(native,processor).eval()
    items=[dict(question=q,answer='unused',sample_id=str(i),eval_id=i,
                visual_features=torch.randn(6,256,8))
           for i,q in enumerate(('What?', 'What is visible? A road. A car.'))]
    batch=PruningBatchCollator(processor,image_seq_len=64,max_length=2048)(items)
    fused=fuse_batch(model,batch)
    selection=[list(range(k)),list(range(384-k,384))]
    compact=compact_prompt(fused,selection)
    image_id=native.config.image_token_id
    assert ((compact['input_ids']==image_id)&compact['attention_mask'].bool()).sum(-1).tolist()==[k,k]
    for row in range(2):
        keep=fused['attention_mask'][row].bool().clone()
        image=fused['image_positions'][row]
        keep[image]=False;keep[image[selection[row]]]=True
        valid=compact['attention_mask'][row].bool()
        assert torch.equal(compact['prompt_positions'][row,valid],fused['position_ids'][row,keep])
        assert torch.equal(compact['inputs_embeds'][row,valid],fused['inputs_embeds'][row,keep])
    adapter=SharedCausalLM(native)
    settings=greedy_config(model,3)
    actual=generate_compacted(adapter,compact,processor.tokenizer,settings)
    slow=copy.deepcopy(settings);slow.use_cache=False
    assert actual==generate_compacted(adapter,compact,processor.tokenizer,slow)
    if k==384:
        expected=native.generate(input_ids=fused['input_ids'],inputs_embeds=fused['inputs_embeds'],
            attention_mask=fused['attention_mask'],generation_config=settings)[:,fused['input_ids'].shape[1]:]
        assert [r['generated_ids'] for r in actual]==expected.tolist()
