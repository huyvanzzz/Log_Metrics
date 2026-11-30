# InternVL2.5-2B implementation checklist

Goal: controlled-length full-test timing comparison of native Base and fixed random
Top-32, in an isolated worktree. No training, attention collector or extra configs.

- [x] Worktree/branch isolated from Visualize at 807d3c0.
- [x] Pinned artifacts and selected test-image download only.
- [x] Resumable FP16 projected cache, native preprocessing/projection oracle, cache ZIP.
- [x] Native six-camera prompts, persisted IDs/quotas/selections.
- [x] Language-only loading; packed-QKV SDPA; aligned mask storage; original RoPE;
      last-position head; vectorized quotas; CPU Top-32 feature gathering before H2D.
- [x] Two resident workers, fixed batch 16, Base barrier then Top-32, durable resume.
- [x] Separate timing/warm-up/preflight, tqdm/ETA, failure/heartbeat handling.
- [x] GPU-free corpus scoring/report/results ZIP and independent fingerprints.
- [x] Reproducible Kaggle notebook and run guide.
- [x] Final local regression and independent review (recorded below).
- [ ] Real T4 x2 checkpoint/kernel/VRAM preflight: executed by notebook on Kaggle;
      unavailable on CPU-only local machine, not claimed as local verification.

## Verification performed

- Full repository regression: **715 passed**, 488.19 seconds. Seven existing
  CPU-only DataLoader pin-memory warnings; no failures.
- Final fresh InternVL subset after integration fixes: **62 passed**, 13.06 seconds.
  This includes newer cases added after the full-suite collection; counts overlap.
- Independent review: no remaining critical/important findings after fixes for
  immutable resume timing, mixed live worker cohorts and standalone report cells.
- Actual native tiny decoder pipeline reached cache → fusion → generation →
  atomic batch commit → report → results ZIP.
- New scorer matched the existing scorer on an actual seven-metric Java fixture.
- Notebook builder matches saved notebook; code cells parse and package compiles.
- Fresh report/workflow imports do not import Torch.
- Original Visualize checkout unchanged; its preexisting untracked figures4papers
  directory was not touched.

## Download-performance follow-up

User requested faster image preparation. The pinned dataset metadata lists 24,442
files with no ZIP/TAR/Parquet image archive. Default image concurrency changed from
2 to 8, with completion-order aggregate tqdm, quiet per-file bars, local reuse and
shared HTTP 429 Retry-After backoff. The benchmark measurement policy is unchanged.
Fresh InternVL suite including concurrency/resume/progress cases: **66 passed**,
14.47 seconds. Download speed on Kaggle has not been measured locally.
