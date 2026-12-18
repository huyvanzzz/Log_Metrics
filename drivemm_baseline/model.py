"""DriveMM loaded without its vision tower, generating from cached image features with the official code."""
from pathlib import Path

from .sources import EOS_IDS, GENERATION, MODEL_ID, MODEL_PATTERNS, MODEL_REVISION


def download_model(directory):
    """The pinned checkpoint files into `directory` (no duplicate copy in the Hugging Face cache)."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_PATTERNS, local_dir=str(directory))
    return Path(path)


def verify_model(directory):
    """Every downloaded checkpoint file against the sha256 / size the Hub reports for the pinned revision."""
    from huggingface_hub import HfApi
    from .sources import sha256
    info = HfApi().model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True)
    directory = Path(directory)
    checked = {}
    for sibling in info.siblings:
        path = directory / sibling.rfilename
        if not path.is_file():
            continue
        if path.stat().st_size != sibling.size:
            raise ValueError(f'{sibling.rfilename}: size differs from the pinned revision')
        if sibling.lfs is not None:
            if sha256(path) != sibling.lfs.sha256:
                raise ValueError(f'{sibling.rfilename}: sha256 differs from the pinned revision')
            checked[sibling.rfilename] = sibling.lfs.sha256
    for name in ('model-00001-of-00004.safetensors', 'model-00004-of-00004.safetensors'):
        if name not in checked:
            raise FileNotFoundError(f'{name} missing or not verified in {directory}')
    return checked


def load_model(model_dir, device='cuda:0'):
    """Official LlavaLlamaForCausalLM, fp16 + sdpa, tower not built, left padding, `encode_images` = identity on features."""
    import torch
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    config = LlavaLlamaForCausalLM.config_class.from_pretrained(str(model_dir))
    # The checkpoint's tower is fine-tuned, so the config makes the official code build and load it; cached features make
    # it unnecessary (and it would cost ~3.5 GB of downloads and ~0.8 GB of VRAM).
    config.mm_tunable_parts = ','.join(p for p in str(getattr(config, 'mm_tunable_parts', '')).split(',')
                                       if p and p != 'mm_vision_tower')
    config.unfreeze_mm_vision_tower = False
    config.delay_load = True
    config.tokenizer_padding_side = 'left'
    model = LlavaLlamaForCausalLM.from_pretrained(str(model_dir), config=config, torch_dtype=torch.float16,
                                                  attn_implementation='sdpa', device_map={'': device},
                                                  low_cpu_mem_usage=True).eval()
    if hasattr(model.get_vision_tower(), 'vision_tower'):
        raise RuntimeError('The vision tower was built; the config flags that skip it did not apply')
    model.encode_images = lambda features: features  # the six cached [729, 4096] maps are already encode_images output
    return model


def generate_batch(model, input_ids, frame_features, *, max_new_tokens=None, min_new_tokens=None, pad_id=128004,
                   eos_ids=EOS_IDS):
    """Greedy decode of len(input_ids) questions; `frame_features[i]` is the [6, 729, 4096] cache entry of question i.

    Returns (new_token_lists, finished_flags). Left padding; positions follow the attention mask.
    """
    import torch
    device = next(model.parameters()).device
    width = max(len(ids) for ids in input_ids)
    tokens = torch.full((len(input_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(input_ids), width), dtype=torch.long)
    for row, ids in enumerate(input_ids):
        tokens[row, width - len(ids):] = torch.tensor(ids, dtype=torch.long)
        mask[row, width - len(ids):] = 1
    images = [feature for frame in frame_features for feature in frame]
    options = dict(GENERATION)
    options['max_new_tokens'] = max_new_tokens or options['max_new_tokens']
    if min_new_tokens:
        options['min_new_tokens'] = min_new_tokens
    with torch.inference_mode():
        out = model.generate(inputs=tokens.to(device), attention_mask=mask.to(device), images=images, image_sizes=None,
                             modalities=['image'] * len(input_ids), **options)
    results, finished = [], []
    for sequence in out.cpu().tolist():
        stop = next((i for i, token in enumerate(sequence) if token in eos_ids), None)
        finished.append(stop is not None)
        results.append(sequence if stop is None else sequence[:stop + 1])
    return results, finished
