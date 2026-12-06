"""Native InternLM2 tiny-model oracle; production never uses these dimensions."""
import torch
from test_internvl_adapter import native


def test_topk_native_greedy_batch_single_and_last_head(native,monkeypatch):
    from internvl_benchmark.adapter import build_adapter,fuse_and_compact
    from internvl_topk_benchmark import generation
    model=build_adapter(native)
    monkeypatch.setattr(generation,'GENERATION',dict(generation.GENERATION,max_new_tokens=4,eos_token_id=63))
    class Tokenizer:
        def decode(self,ids,**kwargs):return str(ids)
    rows=[dict(input_ids=[1,5,5,5,5,6],image_positions=[1,2,3,4],selection=[1,3]),
          dict(input_ids=[1,7,5,5,5,5,6],image_positions=[2,3,4,5],selection=[0,2])]
    features=torch.randn(2,4,32)
    head_lengths=[]
    hook=model.output.register_forward_pre_hook(lambda module,args:head_lengths.append(args[0].shape[-2]))
    try:records=generation.generate_batch(model,Tokenizer(),rows,features)
    finally:hook.remove()
    assert set(head_lengths)=={1}
    for i,row in enumerate(rows):
        single=generation.generate_batch(model,Tokenizer(),[row],features[i:i+1])
        assert records[i]['generated_ids']==single[0]['generated_ids']
        fused=fuse_and_compact(model,[row],features[i:i+1],topk=True)
        assert int(fused['attention_mask'].sum())==len(row['input_ids'])-2
        embeds=fused['inputs_embeds'];positions=fused['prompt_positions'];mask=fused['attention_mask']
        expected=[]
        with torch.inference_mode():
            for step in range(4):
                out=model(inputs_embeds=embeds,position_ids=positions,attention_mask=mask,use_cache=False)
                token=out.logits[:,-1].argmax(-1,keepdim=True);expected.append(int(token))
                if int(token)==63:break
                embeds=torch.cat([embeds,model.get_input_embeddings()(token)],dim=1)
                positions=torch.cat([positions,torch.full_like(token,len(row['input_ids'])+step)],dim=1)
                mask=torch.cat([mask,torch.ones_like(token)],dim=1)
        assert records[i]['generated_ids']==expected
