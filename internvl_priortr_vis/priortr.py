"""Isolated PriorTR 24-layer attention extraction for InternVL2.5-2B (6-camera DriveLM).

Follows the official InternVL implementation in CodeChildCZJ/PriorTR
(image/InternVL/internvl_vtr/strategy/priortr.py & config.py):
- Prior (Q): attention from the pure '\n' token at img_end + 1 (right after the final </img>)
  to all 1,536 visual tokens, mean-aggregated across attention heads.
- Posterior (P): mean attention from all tokens at img_end: (j >= img_end, i.e.
  query_aggregation='question') to all 1,536 visual tokens, mean-aggregated across heads.
- Score (S): FP32 L1-normalized Q and P with eps=1e-10, S = P * log((P + eps) / (Q + eps)).
"""
from __future__ import annotations

from collections import defaultdict
import gc
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

MODEL_ID = 'OpenGVLab/InternVL2_5-2B'
MODEL_REVISION = '573169ee54df216786bb9a189e9a32a060a008cf'
PREPARED_ID = 'huyvanzzz/prepared_data'
PREPARED_REVISION = 'd2a6914f681dbb9148c4ac11e6fa92452010506e'
IMAGE_ID = 'minhdang0901/drivelm-nuscenes-v1-0'
IMAGE_REVISION = '6c4336a5279eaba3f3dfc5b525cc6ba57d55d61a'

CAMERA_KEYS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
IMAGE_TOKEN_ID = 92546
IMG_END_TOKEN_ID = 92545
VISUAL_TOKENS = 1536
TOKENS_PER_CAMERA = 256
NUM_LAYERS = 24
PRIORTR_EPS = 1e-10


def compute_priortr_scores(
    raw_prior: np.ndarray,
    raw_posterior: np.ndarray,
    eps: float = PRIORTR_EPS,
) -> Dict[str, np.ndarray]:
    """Compute FP32 PriorTR distributions Q, P and V-Information scores S and S_pos.

    Matches CodeChildCZJ/PriorTR/image/InternVL/internvl_vtr/strategy/priortr.py.
    """
    q_raw = np.asarray(raw_prior, dtype=np.float32)
    p_raw = np.asarray(raw_posterior, dtype=np.float32)
    if q_raw.shape != p_raw.shape:
        raise ValueError(f'raw_prior shape {q_raw.shape} != raw_posterior shape {p_raw.shape}')
    if q_raw.ndim not in (1, 2):
        raise ValueError(f'Expected 1D or 2D attention arrays, got shape {q_raw.shape}')

    Q = q_raw / (q_raw.sum(axis=-1, keepdims=True) + eps)
    P = p_raw / (p_raw.sum(axis=-1, keepdims=True) + eps)
    S = P * np.log((P + eps) / (Q + eps))
    S = np.nan_to_num(S, nan=0.0, posinf=1e6, neginf=-1e6)
    S = np.clip(S, -1e6, 1e6).astype(np.float32)
    return {
        'Q': Q.astype(np.float32),
        'P': P.astype(np.float32),
        'S': S,
        'S_pos': np.maximum(S, 0.0).astype(np.float32),
    }


def resolve_priortr_positions(
    input_ids: Sequence[int],
    tokenizer,
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
    img_end_token_id: int = IMG_END_TOKEN_ID,
    expected_visual_tokens: int = VISUAL_TOKENS,
) -> Tuple[List[int], int, int, List[int]]:
    """Locate visual token positions, final </img> (img_end), Q anchor (img_end+1 '\n'), and P positions (img_end:)."""
    ids = [int(x) for x in input_ids]
    image_positions = [i for i, tok in enumerate(ids) if tok == image_token_id]
    if len(image_positions) != expected_visual_tokens:
        raise ValueError(f'Expected {expected_visual_tokens} <IMG_CONTEXT> tokens, got {len(image_positions)}')

    img_end = image_positions[-1] + 1
    if img_end >= len(ids) or ids[img_end] != img_end_token_id:
        actual = ids[img_end] if img_end < len(ids) else None
        raise ValueError(f'Expected </img> (id={img_end_token_id}) at index {img_end}, got {actual!r}')

    prior_pos = img_end + 1
    if prior_pos >= len(ids):
        raise ValueError(f'Missing Q anchor token at img_end + 1 ({prior_pos})')
    decoded_anchor = tokenizer.decode([ids[prior_pos]])
    if decoded_anchor != '\n':
        raise ValueError(
            f'Expected pure newline token at img_end + 1 ({prior_pos}), got {decoded_anchor!r} (id={ids[prior_pos]})'
        )

    posterior_positions = list(range(img_end, len(ids)))
    return image_positions, img_end, prior_pos, posterior_positions


def render_prompt(question: str, conv_factory) -> str:
    """Render the exact 6-camera InternVL2.5 DriveLM prompt."""
    conv = conv_factory()
    content = ''.join(f'{camera}:<image>\n' for camera in CAMERA_KEYS) + question
    conv.append_message(conv.roles[0], content)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    if prompt.count('<image>') != len(CAMERA_KEYS):
        raise ValueError(f'Native prompt must contain {len(CAMERA_KEYS)} <image> placeholders')
    for _ in CAMERA_KEYS:
        prompt = prompt.replace('<image>', '<img>' + '<IMG_CONTEXT>' * TOKENS_PER_CAMERA + '</img>', 1)
    return prompt


class ImageResolver:
    """Resolve 6-camera DriveLM image paths from local IMAGE_INPUT or fallback to HF."""

    def __init__(self, image_input: str = ''):
        self.root = Path(image_input).resolve() if image_input else None
        self._by_name: Optional[Dict[str, List[Path]]] = None

    def _build_name_index(self) -> Dict[str, List[Path]]:
        if self._by_name is None:
            index: Dict[str, List[Path]] = defaultdict(list)
            assert self.root is not None
            for candidate in self.root.rglob('*'):
                if candidate.is_file():
                    index[candidate.name].append(candidate)
            self._by_name = index
        return self._by_name

    def resolve(self, raw_path: str) -> Path:
        raw = str(raw_path).replace('\\', '/').lstrip('/')
        relative = raw[5:] if raw.startswith('data/') else raw
        if self.root is not None:
            for candidate in (self.root / raw, self.root / relative):
                if candidate.is_file():
                    return candidate
            matches = self._build_name_index().get(Path(raw).name, [])
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise FileNotFoundError(f'Ambiguous image filename {Path(raw).name} in {self.root}')
            raise FileNotFoundError(f'Missing requested image {raw} in {self.root}')

        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(IMAGE_ID, relative, repo_type='dataset', revision=IMAGE_REVISION))

    def load_six_cameras(self, camera_paths: Dict[str, str]) -> Dict[str, Image.Image]:
        images: Dict[str, Image.Image] = {}
        for cam in CAMERA_KEYS:
            path = self.resolve(camera_paths[cam])
            with Image.open(path) as img:
                images[cam] = img.convert('RGB')
        return images


def _load_conv_factory(model_dir: Path):
    conv_path = model_dir / 'conversation.py'
    mod_name = '_priortr_vis_internvl_conv'
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, str(conv_path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    factory = sys.modules[mod_name].get_conv_template
    return lambda: factory('internvl2_5')


def extract_priortr_all_layers(
    model,
    inputs_embeds,
    image_positions: Sequence[int],
    prior_pos: int,
    posterior_positions: Sequence[int],
    *,
    eps: float = PRIORTR_EPS,
    query_chunk_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Reconstruct exact FP32 post-RoPE attention over all 24 layers in a single forward pass."""
    import torch

    llm = model.language_model.model
    num_layers = len(llm.layers)
    device = inputs_embeds.device
    seq_len = inputs_embeds.shape[1]

    img_idx = torch.tensor(list(image_positions), dtype=torch.long, device=device)
    q_prior_idx = torch.tensor([int(prior_pos)], dtype=torch.long, device=device)
    q_post_idx = torch.tensor(list(posterior_positions), dtype=torch.long, device=device)
    key_idx = torch.arange(seq_len, device=device)

    raw_prior = np.zeros((num_layers, img_idx.numel()), dtype=np.float32)
    raw_post = np.zeros((num_layers, img_idx.numel()), dtype=np.float32)
    handles = []
    state = {}

    with torch.inference_mode():
        try:
            for layer_idx in range(num_layers):
                attn = llm.layers[layer_idx].attention

                def pre_hook(module, args, kwargs, idx=layer_idx):
                    bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                    state[idx] = bound.get('position_ids')

                def proj_hook(module, args, packed, attn_mod=attn, idx=layer_idx):
                    b, t, _ = packed.shape
                    if b != 1:
                        raise ValueError(f'Single-sample visualizer expects batch=1, got {b}')
                    g = attn_mod.num_key_value_groups
                    d = attn_mod.head_dim
                    h = attn_mod.num_key_value_heads
                    p = packed.view(b, t, h, g + 2, d)
                    q = p[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
                    k = p[..., -2, :].transpose(1, 2)

                    mod = importlib.import_module(type(attn_mod).__module__)
                    pos_ids = state.pop(idx, None)
                    if pos_ids is None:
                        pos_ids = torch.arange(t, device=q.device)[None]
                    cos, sin = attn_mod.rotary_emb(k, seq_len=t)
                    q, k = mod.apply_rotary_pos_emb(q, k, cos, sin, pos_ids)
                    k_full = mod.repeat_kv(k, g)[0].float()
                    q_full = q[0].float()
                    scale = d ** -0.5

                    def mean_attn_to_visual(q_positions: torch.Tensor) -> torch.Tensor:
                        total = torch.zeros(img_idx.numel(), dtype=torch.float32, device=q.device)
                        for start in range(0, q_positions.numel(), query_chunk_size):
                            qp = q_positions[start:start + query_chunk_size]
                            scores = (q_full[:, qp] @ k_full.transpose(-2, -1)) * scale
                            causal = key_idx[None, :] <= qp[:, None]
                            probs = scores.masked_fill(~causal[None], float('-inf')).softmax(dim=-1).mean(dim=0)
                            total += probs[:, img_idx].sum(dim=0)
                        return total / q_positions.numel()

                    raw_prior[idx] = mean_attn_to_visual(q_prior_idx).cpu().numpy()
                    raw_post[idx] = mean_attn_to_visual(q_post_idx).cpu().numpy()

                handles.append(attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
                handles.append(attn.wqkv.register_forward_hook(proj_hook))

            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
            llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
        finally:
            for handle in handles:
                handle.remove()

    return compute_priortr_scores(raw_prior, raw_post, eps=eps)


class PriorTRVisualizer:
    """High-level loader and runner for 24-layer PriorTR visualization on Kaggle."""

    def __init__(
        self,
        *,
        adapter_repo: str = '',
        adapter_revision: str = 'main',
        image_input: str = '',
        prepared_input: str = '',
        base_input: str = '',
        device: Optional[str] = None,
    ):
        import torch
        import torchvision.transforms as T
        from huggingface_hub import hf_hub_download, snapshot_download
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.adapter_repo = adapter_repo
        self.adapter_revision = adapter_revision
        self.image_resolver = ImageResolver(image_input)

        if base_input:
            self.model_dir = Path(base_input).resolve()
        else:
            self.model_dir = Path(
                snapshot_download(
                    MODEL_ID,
                    revision=MODEL_REVISION,
                    allow_patterns=['*.json', '*.py', '*.safetensors', '*.model', '*.txt', '*.tiktoken'],
                )
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), trust_remote_code=True, use_fast=False, local_files_only=True
        )
        if self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>') != IMAGE_TOKEN_ID:
            raise ValueError('Unexpected <IMG_CONTEXT> token ID')
        if self.tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
            raise ValueError('Unexpected </img> token ID')
        self.conv_factory = _load_conv_factory(self.model_dir)

        if adapter_repo:
            from peft import PeftModel

            adapter_dir = Path(snapshot_download(adapter_repo, revision=adapter_revision))
            model = AutoModel.from_pretrained(
                str(self.model_dir),
                torch_dtype=torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            model.language_model = PeftModel.from_pretrained(
                model.language_model, str(adapter_dir), is_trainable=False
            ).merge_and_unload(safe_merge=True)
            self.model = model.to(device=self.device, dtype=self.dtype).eval()
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
        else:
            self.model = AutoModel.from_pretrained(
                str(self.model_dir),
                torch_dtype=self.dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).to(self.device).eval()

        self.num_layers = len(self.model.language_model.model.layers)
        if self.num_layers != NUM_LAYERS:
            raise ValueError(f'Expected {NUM_LAYERS} LLM layers, got {self.num_layers}')

        self.transform = T.Compose([
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        if prepared_input:
            p = Path(prepared_input)
            prepared_file = p if p.is_file() else next(p.rglob('test.jsonl'))
        else:
            prepared_file = Path(
                hf_hub_download(PREPARED_ID, 'test.jsonl', repo_type='dataset', revision=PREPARED_REVISION)
            )
        self.rows = [json.loads(line) for line in prepared_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        self._targets_by_eval_id = self._load_localization_targets()

    def _load_localization_targets(self, localization_dir: str = '') -> Dict[int, List[dict]]:
        root = Path(localization_dir) if localization_dir else (Path(__file__).resolve().parents[1] / 'data' / 'drivelm_attention_v1')
        targets_map: Dict[int, List[dict]] = {}
        for name in ('localization_with_coordinates.jsonl', 'localization_without_coordinates.jsonl'):
            path = root / name
            if not path.is_file():
                continue
            for line in path.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                eval_id = int(row['eval_id'])
                targets = row.get('targets') or []
                if targets:
                    targets_map[eval_id] = targets
        return targets_map

    def suggest_distinct_frames(self, count: int = 10) -> List[Tuple[int, str, str]]:
        """Return up to `count` sample indices from distinct 6-camera frames."""
        seen = set()
        picked = []
        for idx, row in enumerate(self.rows):
            fkey = tuple(row['camera_paths'][cam] for cam in CAMERA_KEYS)
            if fkey not in seen:
                seen.add(fkey)
                picked.append((idx, str(row.get('sample_id', idx)), row['question']))
                if len(picked) >= count:
                    break
        return picked

    def suggest_localization_samples(
        self,
        per_camera: int = 2,
        include_without_coords: int = 2,
        localization_dir: str = '',
    ) -> List[Tuple[int, str, str, str]]:
        """Return focused localization sample indices (eval_id == SAMPLE_INDEX) balanced across all 6 cameras."""
        root = Path(localization_dir) if localization_dir else (Path(__file__).resolve().parents[1] / 'data' / 'drivelm_attention_v1')
        with_coords = root / 'localization_with_coordinates.jsonl'
        without_coords = root / 'localization_without_coordinates.jsonl'
        if not with_coords.is_file():
            return [(idx, 'all', 'fallback', q) for idx, _sid, q in self.suggest_distinct_frames(per_camera * 6)]

        rows_wc = [json.loads(line) for line in with_coords.read_text(encoding='utf-8').splitlines() if line.strip()]
        by_cam: Dict[str, List[dict]] = {cam: [] for cam in CAMERA_KEYS}
        for row in rows_wc:
            targets = row.get('targets') or []
            if len(targets) == 1 and targets[0].get('camera') in by_cam:
                by_cam[targets[0]['camera']].append(row)

        picked: List[Tuple[int, str, str, str]] = []
        seen_frames = set()
        for cam in CAMERA_KEYS:
            added = 0
            for row in by_cam[cam]:
                fkey = tuple(row['camera_paths'][c] for c in CAMERA_KEYS)
                if fkey in seen_frames:
                    continue
                seen_frames.add(fkey)
                picked.append((int(row['eval_id']), cam, 'with_coords', row['question']))
                added += 1
                if added >= per_camera:
                    break

        if without_coords.is_file() and include_without_coords > 0:
            rows_wo = [json.loads(line) for line in without_coords.read_text(encoding='utf-8').splitlines() if line.strip()]
            added = 0
            for row in rows_wo:
                targets = row.get('targets') or []
                if len(targets) == 1:
                    cam = str(targets[0].get('camera', ''))
                    picked.append((int(row['eval_id']), cam, 'no_coords', row['question']))
                    added += 1
                    if added >= include_without_coords:
                        break
        return picked

    def run_sample(self, sample_index: int, *, eps: float = PRIORTR_EPS) -> Dict[str, object]:
        """Run one DriveLM sample by index and extract 24-layer Q, P, S, S_pos maps."""
        import torch

        if not (0 <= sample_index < len(self.rows)):
            raise IndexError(f'sample_index={sample_index} out of range [0, {len(self.rows) - 1}]')
        row = self.rows[sample_index]
        images = self.image_resolver.load_six_cameras(row['camera_paths'])
        prompt = render_prompt(row['question'], self.conv_factory)
        ids = self.tokenizer(prompt, add_special_tokens=True, truncation=False)['input_ids']
        image_positions, img_end, prior_pos, posterior_positions = resolve_priortr_positions(ids, self.tokenizer)

        with torch.inference_mode():
            pixel_values = torch.stack([self.transform(images[cam]) for cam in CAMERA_KEYS], dim=0).to(
                device=self.device, dtype=self.dtype
            )
            vit_embeds = self.model.extract_feature(pixel_values).reshape(VISUAL_TOKENS, -1)
            input_ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
            inputs_embeds = self.model.language_model.get_input_embeddings()(input_ids_t).clone()
            inputs_embeds[0, image_positions] = vit_embeds.to(dtype=inputs_embeds.dtype)

        maps = extract_priortr_all_layers(
            self.model,
            inputs_embeds,
            image_positions,
            prior_pos,
            posterior_positions,
            eps=eps,
        )

        return {
            'sample_index': int(sample_index),
            'sample_id': str(row.get('sample_id', sample_index)),
            'question': row['question'],
            'answer': row.get('answer', ''),
            'images': images,
            'targets': self._targets_by_eval_id.get(int(sample_index), []),
            'prompt_len': len(ids),
            'img_end': img_end,
            'prior_pos': prior_pos,
            'num_posterior_tokens': len(posterior_positions),
            **maps,
        }
