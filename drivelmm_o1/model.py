"""Part B model: the checkpoint's own InternVLChatModel (vendored remote code, LoRA left unmerged, bf16) + SDPA attention."""
import torch

from . import attention
from .prompt import IMG_CONTEXT
from .remote.configuration_internvl_chat import InternVLChatConfig
from .remote.modeling_internvl_chat import InternVLChatModel
from .remote.tokenization_internlm2 import InternLM2Tokenizer


def load_tokenizer(checkpoint_dir):
    return InternLM2Tokenizer.from_pretrained(str(checkpoint_dir))


def load_model(checkpoint_dir, device='cuda:0', dtype=torch.bfloat16, drop_vision=False, capture=None):
    """Load every tensor strictly (missing/unexpected keys are errors) and install SDPA (+ optional attention capture).

    `drop_vision`: cache mode feeds `visual_features`, so the ViT is freed after loading (~0.6B parameters)."""
    config = InternVLChatConfig.from_pretrained(str(checkpoint_dir))
    model, info = InternVLChatModel.from_pretrained(str(checkpoint_dir), config=config, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                    use_flash_attn=False, device_map={'': device}, output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    if problems:
        raise RuntimeError(f'checkpoint did not load cleanly: { {k: v[:5] for k, v in problems.items()} }')
    model.eval()
    install(model, capture)
    if drop_vision:
        model.vision_model = None
    return model


def install(model, capture=None):
    attention.install(model.language_model, capture)
    return model


def set_image_token(model, tokenizer):
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
    return model.img_context_token_id


def capture_for(checkpoint_dir):
    """Attention capture sized from the checkpoint config: layers x (6 views * tokens per view)."""
    import json
    from pathlib import Path
    from .attention import Capture
    from .prompt import NUM_VIEWS
    config = json.loads((Path(checkpoint_dir) / 'config.json').read_text(encoding='utf-8'))
    size = config['force_image_size'] or config['vision_config']['image_size']
    per_view = int((size // config['vision_config']['patch_size']) ** 2 * config['downsample_ratio'] ** 2)
    return Capture(config['llm_config']['num_hidden_layers'], NUM_VIEWS * per_view)
