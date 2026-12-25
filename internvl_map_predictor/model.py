"""MAP Eq. 3 lightweight AttentionPredictor, KL training loop, and online test prediction."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from internvl_benchmark.store import atomic_json
from .config import PREDICTOR_CFG, TRAIN_CFG
from .data import padded_question_batch


def rotate_half_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 1_000_000.0) -> torch.Tensor:
    """InternLM2 rotate-half RoPE in FP32 on x [..., T, d] with integer positions [..., T]."""
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f'RoPE dimension must be even, got {d}')
    inv = 1.0 / (float(base) ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / float(d)))
    freqs = positions.float()[..., None] * inv
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    half = d // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class AttentionPredictor(nn.Module):
    """MAP Eq. 3: p_hat_n = (1/M) * sum_m softmax_n(<W_Q f_T(t_m), W_K f_V(v_n)> / sqrt(d))."""

    def __init__(
        self,
        input_dim: int = PREDICTOR_CFG['input_dim'],
        hidden_dim: int = PREDICTOR_CFG['hidden_dim'],
        proj_dim: int = PREDICTOR_CFG['proj_dim'],
        rope_base: float = PREDICTOR_CFG['rope_base'],
    ):
        super().__init__()
        self.config = dict(
            input_dim=int(input_dim),
            hidden_dim=int(hidden_dim),
            proj_dim=int(proj_dim),
            rope_base=float(rope_base),
        )
        self.f_t = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
        )
        self.f_v = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
        )
        self.w_q = nn.Linear(int(hidden_dim), int(proj_dim), bias=False)
        self.w_k = nn.Linear(int(hidden_dim), int(proj_dim), bias=False)

    def forward(
        self,
        text_embeds: torch.Tensor,
        text_pos: torch.Tensor,
        text_mask: torch.Tensor,
        visual_embeds: torch.Tensor,
        visual_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Return log p_hat [B, N] FP32."""
        q = rotate_half_rope(self.w_q(self.f_t(text_embeds.float())), text_pos, self.config['rope_base'])
        k = rotate_half_rope(self.w_k(self.f_v(visual_embeds.float())), visual_pos, self.config['rope_base'])
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(q.shape[-1]))  # [B, M, N]
        probs = logits.softmax(dim=-1) * text_mask.to(dtype=logits.dtype).unsqueeze(-1)
        denom = text_mask.to(dtype=logits.dtype).sum(dim=1, keepdim=True).clamp_min(1.0)
        p_hat = probs.sum(dim=1) / denom
        return p_hat.clamp_min(1e-12).log()


def kl_loss(target_p: torch.Tensor, log_p_hat: torch.Tensor) -> torch.Tensor:
    """Exact KL(target_p || p_hat) averaged over batch, with safe 0 * log 0 = 0."""
    p = target_p.float().clamp_min(0.0)
    log_p = torch.where(p > 0.0, p.clamp_min(1e-12).log(), torch.zeros_like(p))
    return torch.where(p > 0.0, p * (log_p - log_p_hat.float()), torch.zeros_like(p)).sum(dim=-1).mean()


def save_predictor(path, model: AttentionPredictor, meta: dict) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=dict(model.config), state_dict=model.state_dict(), meta=dict(meta)), dst)
    return dst


def load_predictor(path, *, device='cpu') -> tuple[AttentionPredictor, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = AttentionPredictor(**payload['config']).to(device)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval()
    return model, payload.get('meta', {})


def _load_visual_batch(cache_reader, frame_indices: np.ndarray, device) -> torch.Tensor:
    frames = [np.asarray(cache_reader[int(f)], dtype=np.float32).reshape(-1, 2048) for f in frame_indices.tolist()]
    return torch.from_numpy(np.stack(frames, axis=0)).to(device=device, dtype=torch.float32, non_blocking=(device.type == 'cuda'))


def train_predictor(
    out_dir,
    *,
    train_packed: dict[str, np.ndarray],
    embedding_table: np.ndarray,
    frame_indices: np.ndarray,
    p_star_path,
    split: np.ndarray,
    cache_reader,
    predictor_cfg: dict | None = None,
    train_cfg: dict | None = None,
    device: str = 'cuda:0',
    progress=lambda **kw: None,
) -> dict:
    """Train MAP Eq. 3 AttentionPredictor for `epochs` in FP32 (TF32 off), saving best checkpoint by val KL."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pcfg = dict(PREDICTOR_CFG, **(predictor_cfg or {}))
    tcfg = dict(TRAIN_CFG, **(train_cfg or {}))

    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(int(tcfg['seed']))
    rng = np.random.default_rng(int(tcfg['seed']))

    model = AttentionPredictor(**pcfg).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    emb_t = torch.from_numpy(np.asarray(embedding_table, dtype=np.float32)).to(dev)
    p_star_mm = np.load(p_star_path, mmap_mode='r')

    train_idx = np.flatnonzero(split == 0)
    val_idx = np.flatnonzero(split == 1)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(f'Empty train/val split: train={len(train_idx)}, val={len(val_idx)}')

    epochs = int(tcfg['epochs'])
    bs = int(tcfg['batch_size'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg['lr']), weight_decay=float(tcfg['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = []
    best_val_kl = float('inf')
    best_epoch = -1
    ckpt_path = out / 'best_predictor.pt'

    def _run_val() -> float:
        model.eval()
        tot_loss = 0.0
        tot_n = 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), bs):
                b_idx = val_idx[s:s + bs]
                ids, q_pos, mask = padded_question_batch(train_packed, b_idx)
                t_emb = emb_t[torch.from_numpy(ids).to(dev)]
                t_pos = torch.from_numpy(q_pos).to(dev)
                t_mask = torch.from_numpy(mask).to(dev)
                v_emb = _load_visual_batch(cache_reader, frame_indices[b_idx], dev)
                v_pos = torch.from_numpy(train_packed['image_positions'][b_idx]).to(dev)
                tgt = torch.from_numpy(np.asarray(p_star_mm[b_idx], dtype=np.float32)).to(dev)
                loss = kl_loss(tgt, model(t_emb, t_pos, t_mask, v_emb, v_pos))
                tot_loss += float(loss.item()) * len(b_idx)
                tot_n += len(b_idx)
        return tot_loss / max(1, tot_n)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(train_idx)
        tr_loss_sum = 0.0
        tr_n = 0
        for s in range(0, len(perm), bs):
            b_idx = perm[s:s + bs]
            ids, q_pos, mask = padded_question_batch(train_packed, b_idx)
            t_emb = emb_t[torch.from_numpy(ids).to(dev)]
            t_pos = torch.from_numpy(q_pos).to(dev)
            t_mask = torch.from_numpy(mask).to(dev)
            v_emb = _load_visual_batch(cache_reader, frame_indices[b_idx], dev)
            v_pos = torch.from_numpy(train_packed['image_positions'][b_idx]).to(dev)
            tgt = torch.from_numpy(np.asarray(p_star_mm[b_idx], dtype=np.float32)).to(dev)

            optimizer.zero_grad(set_to_none=True)
            log_pred = model(t_emb, t_pos, t_mask, v_emb, v_pos)
            loss = kl_loss(tgt, log_pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg['grad_clip']))
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(b_idx)
            tr_n += len(b_idx)

        scheduler.step()
        train_kl = tr_loss_sum / max(1, tr_n)
        val_kl = _run_val()
        elapsed = time.perf_counter() - t0
        row = dict(
            epoch=epoch,
            train_kl=round(train_kl, 6),
            val_kl=round(val_kl, 6),
            lr=float(optimizer.param_groups[0]['lr']),
            elapsed_s=round(elapsed, 2),
        )
        history.append(row)
        if val_kl < best_val_kl:
            best_val_kl = val_kl
            best_epoch = epoch
            save_predictor(ckpt_path, model, meta=dict(best_epoch=best_epoch, best_val_kl=best_val_kl, num_params=n_params))
        progress(stage=f'train_ep{epoch}/{epochs}', processed=epoch, train_kl=train_kl, val_kl=val_kl)

    summary = dict(
        num_params=n_params,
        predictor_cfg=pcfg,
        train_cfg=tcfg,
        train_rows=int(len(train_idx)),
        val_rows=int(len(val_idx)),
        best_epoch=int(best_epoch),
        best_val_kl=round(float(best_val_kl), 6),
        history=history,
    )
    atomic_json(out / 'train_history.json', summary)
    return summary


@torch.inference_mode()
def predict_test_attention(
    model: AttentionPredictor,
    test_packed: dict[str, np.ndarray],
    embedding_table: np.ndarray,
    cache_reader,
    test_frame_indices: np.ndarray,
    *,
    batch_size: int = 32,
    device: str = 'cuda:0',
) -> np.ndarray:
    """Run trained AttentionPredictor online on all test rows (NO LLM attention!). Returns (N, 1536) FP32."""
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(dev).eval()
    emb_t = torch.from_numpy(np.asarray(embedding_table, dtype=np.float32)).to(dev)
    n = len(test_frame_indices)
    visual = int(test_packed['image_positions'].shape[1])
    out = np.empty((n, visual), dtype=np.float32)

    for s in range(0, n, int(batch_size)):
        e = min(n, s + int(batch_size))
        b_idx = np.arange(s, e, dtype=np.int64)
        ids, q_pos, mask = padded_question_batch(test_packed, b_idx)
        t_emb = emb_t[torch.from_numpy(ids).to(dev)]
        t_pos = torch.from_numpy(q_pos).to(dev)
        t_mask = torch.from_numpy(mask).to(dev)
        v_emb = _load_visual_batch(cache_reader, test_frame_indices[b_idx], dev)
        v_pos = torch.from_numpy(test_packed['image_positions'][b_idx]).to(dev)
        probs = model(t_emb, t_pos, t_mask, v_emb, v_pos).exp().cpu().numpy()
        out[s:e] = probs

    if not np.isfinite(out).all() or (out < 0.0).any():
        raise ValueError('Non-finite or negative predicted attention')
    return out
