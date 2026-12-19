"""Vision tower = checkpoint's InternViT + pixel shuffle + mlp1, loaded strictly from the vision tensors only.

Mirrors InternVLChatModel.extract_feature / pixel_shuffle of the vendored remote code (select_layer -1, ps_version v2)."""
import json
from pathlib import Path

import torch
from torch import nn

from ..remote.configuration_intern_vit import InternVisionConfig
from ..remote.modeling_intern_vit import InternVisionModel
from ..sources import VISION_PREFIXES


class VisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config['vision_config']
        self.downsample_ratio = config['downsample_ratio']
        self.select_layer = config['select_layer']
        self.ps_version = config['ps_version']
        if self.select_layer != -1 or self.ps_version != 'v2':
            raise NotImplementedError('only select_layer=-1 and ps_version=v2 are used by this checkpoint')
        vision_config = InternVisionConfig(**{k: v for k, v in vision.items() if k not in ('model_type', 'architectures', 'transformers_version')})
        vision_config.use_flash_attn = False
        self.vision_model = InternVisionModel(vision_config)
        vit, llm = vision['hidden_size'], config['llm_config']['hidden_size']
        ratio = int(1 / self.downsample_ratio) ** 2
        self.mlp1 = nn.Sequential(nn.LayerNorm(vit * ratio), nn.Linear(vit * ratio, llm), nn.GELU(), nn.Linear(llm, llm))

    def pixel_shuffle(self, x):
        n, w, h, c = x.size()
        scale = self.downsample_ratio
        x = x.view(n, w, int(h * scale), int(c / scale)).permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
        return x.permute(0, 2, 1, 3).contiguous()

    @torch.no_grad()
    def forward(self, pixel_values):
        embeds = self.vision_model(pixel_values=pixel_values, output_hidden_states=False, return_dict=True).last_hidden_state
        embeds = embeds[:, 1:, :]
        side = int(embeds.shape[1] ** 0.5)
        embeds = self.pixel_shuffle(embeds.reshape(embeds.shape[0], side, side, -1))
        return self.mlp1(embeds.reshape(embeds.shape[0], -1, embeds.shape[-1]))


def load_tower(checkpoint_dir, dtype=torch.float32, device='cpu'):
    """Build the tower and load exactly the vision_model.* and mlp1.* tensors from the shards that hold them (strict)."""
    from safetensors import safe_open
    checkpoint_dir = Path(checkpoint_dir)
    config = json.loads((checkpoint_dir / 'config.json').read_text(encoding='utf-8'))
    weight_map = json.loads((checkpoint_dir / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
    tower = VisionTower(config)
    wanted = {key: name for key, name in weight_map.items() if key.startswith(VISION_PREFIXES)}
    expected = set(tower.state_dict())
    if set(wanted) != expected:
        raise RuntimeError(f'vision tensors in the index differ from the tower: missing={sorted(expected - set(wanted))[:5]} '
                           f'extra={sorted(set(wanted) - expected)[:5]}')
    state = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(str(checkpoint_dir / shard), framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key in wanted:
                    state[key] = handle.get_tensor(key)
    tower.load_state_dict(state, strict=True)
    return tower.to(device=device, dtype=dtype).eval()
