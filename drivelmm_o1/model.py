"""Part B model: the checkpoint's own InternVLChatModel (vendored remote code, bf16) + LoRA merged once after loading + SDPA attention."""
import torch

from . import attention
from .merge import merge_lora
from .prompt import IMG_CONTEXT
from .remote.configuration_internvl_chat import InternVLChatConfig
from .remote.modeling_internvl_chat import InternVLChatModel
from .remote.tokenization_internlm2 import InternLM2Tokenizer


def load_tokenizer(checkpoint_dir):
    return InternLM2Tokenizer.from_pretrained(str(checkpoint_dir))


def load_model(checkpoint_dir, device='cuda:0', dtype=torch.bfloat16, drop_vision=False, capture=None, merge=True, probe_ids=None):
    """Load every tensor strictly (missing/unexpected keys are errors), merge the LoRA once (fp32 per module -> `dtype`), install SDPA (+ optional attention capture).

    `merge=False` keeps the adapters (only tests use it, to compare against the merged model); `probe_ids` [1,T] token ids enable the
    before/after logits check of the merge. The merge report is kept in `model.merge_report`.

    `drop_vision`: cache mode feeds `visual_features`, so the ViT is freed after loading (~0.6B parameters)."""
    config = InternVLChatConfig.from_pretrained(str(checkpoint_dir))
    model, info = InternVLChatModel.from_pretrained(str(checkpoint_dir), config=config, torch_dtype=dtype, low_cpu_mem_usage=True,
                                                    use_flash_attn=False, device_map={'': device}, output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    if problems:
        raise RuntimeError(f'checkpoint did not load cleanly: { {k: v[:5] for k, v in problems.items()} }')
    model.eval()
    model.merge_report = merge_lora(model, probe_ids) if merge else None
    install(model, capture)
    if drop_vision:
        model.vision_model = None
    return model


class LastPositionHead(torch.nn.Module):
    """lm_head that only looks at the last position. generate() only ever reads the last position's logits, but the checkpoint's code
    computes (and upcasts to fp32) the logits of every prompt token: 0.8 GB per sample, which caps the batch size. Same maths, same row."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, hidden_states):
        return self.head(hidden_states[:, -1:, :])


def install(model, capture=None):
    attention.install(model.language_model, capture)
    if not isinstance(model.language_model.output, LastPositionHead):
        model.language_model.output = LastPositionHead(model.language_model.output)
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
