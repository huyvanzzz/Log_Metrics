"""Natural-EOS native generation with pre-decoder-block-0 pruning."""
import torch
from transformers import GenerationConfig
from .config import GENERATION


@torch.inference_mode()
def generate_batch(model, tokenizer, rows, projected):
    from internvl_benchmark.adapter import fuse_and_compact

    fused = fuse_and_compact(model, rows, projected, topk=True)
    width = fused['input_ids'].shape[1]
    result = model.generate(**fused, generation_config=GenerationConfig(**GENERATION))[:, width:].cpu().tolist()
    records = []
    for ids in result:
        stopped = GENERATION['eos_token_id'] in ids
        if stopped:
            ids = ids[:ids.index(GENERATION['eos_token_id']) + 1]
        records.append(
            dict(
                prediction=tokenizer.decode(ids, skip_special_tokens=True),
                generated_ids=ids,
                generated_length=len(ids),
                stop_reason='eos' if stopped else 'length',
            )
        )
    return records
