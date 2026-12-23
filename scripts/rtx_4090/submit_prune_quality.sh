#!/usr/bin/env bash
# Self-contained single-command RTX 4090 quality benchmark (MVPruner / FastV) on DriveLMM-o1 8B for `submit`.
# Generates predictions.jsonl + offline MCQ acc.json (no efficiency timing, no GPT judge API calls).
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   # 1. Smoke test (10 samples, checks VRAM & pipeline):
#   curl -fL -o ~/run_drivelmmo1_q.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_prune_quality.sh \
#     && chmod +x ~/run_drivelmmo1_q.sh && LIMIT=10 submit ~/run_drivelmmo1_q.sh --gpu-memory 22000
#
#   # 2. Full run (all 4,634 questions, default 4 configs):
#   submit ~/run_drivelmmo1_q.sh --gpu-memory 22000
#
# Optional env overrides: CONFIGS, BATCH_SIZE (default 4), LIMIT (smoke test), OUT_HOME, CONDA_BIN, REPO_URL, REPO_BRANCH, CACHE_DATASET.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
CONFIGS="${CONFIGS:-mvpruner_153 mvpruner_76 fastv_153 fastv_76}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LIMIT="${LIMIT:-}"
PROBE_BATCH="${PROBE_BATCH:-0}"
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality}"

KNOWN=" mvpruner_153 mvpruner_76 fastv_153 fastv_76 "
for cfg in $CONFIGS; do
    if [[ "$KNOWN" != *" $cfg "* ]]; then
        echo "unknown config: $cfg (choose from:$KNOWN)" >&2
        exit 2
    fi
done

WORK_TMP="/tmp/uet_drivelmmo1_q_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/outputs" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME"
export HF_HOME="$WORK_TMP/hf_cache"

# Python 3.10 polyfill for hashlib.file_digest + repo-pinned packages in /tmp only (never installed into rg-lora).
cat << 'PY' > "$WORK_TMP/pycompat/sitecustomize.py"
import hashlib
if not hasattr(hashlib, "file_digest"):
    def _file_digest(fileobj, digest, /):
        h = hashlib.new(digest) if isinstance(digest, str) else digest()
        for chunk in iter(lambda: fileobj.read(1 << 20), b""):
            h.update(chunk)
        return h
    hashlib.file_digest = _file_digest
PY
PIP_USER=0 pip install -q --no-cache-dir --no-deps --target "$WORK_TMP/pycompat" \
    transformers==4.46.3 tokenizers==0.20.4 sentencepiece==0.2.1 peft==0.13.2 einops
export PYTHONPATH="$WORK_TMP/pycompat:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== 1. Clone repo, download Part A cache and 8B checkpoint into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"

curl -fL -sS -o "$WORK_TMP/data/cache.zip" "https://www.kaggle.com/api/v1/datasets/download/$CACHE_DATASET"
mkdir -p "$WORK_TMP/data/cache"
unzip -oq "$WORK_TMP/data/cache.zip" -d "$WORK_TMP/data/cache"
rm -f "$WORK_TMP/data/cache.zip"
CACHE_DIR=""
while IFS= read -r manifest; do
    if [ -f "$(dirname "$manifest")/features.f16" ]; then CACHE_DIR="$(dirname "$manifest")"; break; fi
done < <(find "$WORK_TMP/data/cache" -name manifest.json)
if [ -z "$CACHE_DIR" ]; then echo "no manifest.json + features.f16 in the cache download" >&2; exit 2; fi

cd "$WORK_TMP/repo"
python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"

OUTPUT_DIR="$WORK_TMP/outputs"
{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:    $CONFIGS"
    echo "batch_size: $BATCH_SIZE"
    echo "limit:      ${LIMIT:-full}"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/run_info.txt"

if [ "$PROBE_BATCH" = "1" ]; then
    echo "=== 1b. Worst-case VRAM batch probe (longest prompt, max_new_tokens=2000) ==="
    python - "$WORK_TMP/ckpt" "$CACHE_DIR" "$CONFIGS" << 'PY' 2>&1 | tee "$OUT_HOME/batch_probe.txt"
import gc, sys, torch
from drivelmm_o1.data import load_samples
from drivelmm_o1.merge import make_probe
from drivelmm_o1.model import load_model, load_tokenizer
from drivelmm_o1.runner import CacheSource, Engine
from drivelmm_o1.vision_cache.cache import FeatureStore
from drivelmm_o1_prune import config
from drivelmm_o1_prune.engine import PruningSession
from drivelmm_o1_prune.positions import positions

ckpt, cache_dir, cfgs = sys.argv[1], sys.argv[2], sys.argv[3].split()
samples = load_samples()
tok = load_tokenizer(ckpt)
dtype = getattr(torch, config.DTYPE)
model = load_model(ckpt, device='cuda:0', dtype=dtype, drop_vision=True, capture=None, probe_ids=make_probe(tok, samples))
engine = Engine(model, tok, capture=None, device='cuda:0', max_new_tokens=config.GENERATION['max_new_tokens'],
                min_new_tokens=config.GENERATION['min_new_tokens'])
store = FeatureStore.open(cache_dir, verify=False)
source = CacheSource(store, 'cuda:0', dtype=dtype, tokens_per_view=engine.tokens_per_view)
entries = engine.encode_all(samples)
longest = max(entries, key=lambda e: len(e['ids']))
row = dict(input_ids=longest['ids'], **positions(longest, eos_id=engine.eos_id))
feat1 = source.visual([longest])['visual_features'].reshape(1, engine.image_tokens, -1)
print(f"Longest prompt: {len(longest['ids'])} tokens (max_new_tokens={engine.max_new_tokens})")
for cfg in cfgs:
    method = config.method_config(cfg)
    for b in (4, 8, 12, 16, 24, 32):
        session = None
        try:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            session = PruningSession(model.language_model, method, batch_capacity=b, max_prompt_length=len(longest['ids']),
                                     max_new_tokens=engine.max_new_tokens, visual_tokens=engine.image_tokens,
                                     num_views=engine.views, pad_id=engine.pad_id)
            logits, _ = session.prefill([row] * b, feat1.expand(b, -1, -1).contiguous(), use_cache=True)
            nxt = logits[:, -1].argmax(-1)
            for _ in range(2):
                nxt = session.decode(nxt)[:, -1].argmax(-1)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"  [{cfg}] B={b:2d} -> OK  peak_vram={peak:.2f} GB")
        except torch.cuda.OutOfMemoryError:
            print(f"  [{cfg}] B={b:2d} -> OOM")
            break
        finally:
            if session is not None:
                session.close()
            del session
            gc.collect(); torch.cuda.empty_cache()
PY
fi

echo "=== 2. Generate predictions & compute offline MCQ ACC ($CONFIGS) ==="
for cfg in $CONFIGS; do
    mkdir -p "$OUTPUT_DIR/$cfg" "$OUT_HOME/$cfg"
    # Seed prior partial/completed outputs from $OUT_HOME for cross-job resume
    if [ -f "$OUT_HOME/$cfg/predictions.jsonl" ]; then
        cp -f "$OUT_HOME/$cfg"/* "$OUTPUT_DIR/$cfg/" 2>/dev/null || true
    fi

    gen_args=(generate --config "$cfg" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
              --out "$OUTPUT_DIR" --batch-size "$BATCH_SIZE" --device cuda:0)
    acc_args=(acc --run-dir "$OUTPUT_DIR/$cfg")
    if [ -n "$LIMIT" ]; then
        gen_args+=(--limit "$LIMIT")
        acc_args+=(--partial)
    fi

    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_prune "${gen_args[@]}"
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune "${acc_args[@]}"

    # Save compact results immediately after each config finishes (~3 MB/config)
    for f in predictions.jsonl acc.json run.json resources.json merge.json; do
        [ -f "$OUTPUT_DIR/$cfg/$f" ] && cp -f "$OUTPUT_DIR/$cfg/$f" "$OUT_HOME/$cfg/"
    done
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
done

echo "=== Done! All results saved under $OUT_HOME ==="
