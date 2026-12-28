#!/usr/bin/env bash
# Self-contained single-command quality run of prune2drive_76_pre on DriveLMM-o1 8B for `submit`, on ONE RTX 4090: exactly the 76
# visual tokens the finished prune2drive_76 run kept after layer 0, cut before the LLM instead. Compare with prune2drive_76 (same
# tokens, after layer 0) and tfps_pre_76 (same rule before the LLM, other tokens).
# The tokens are in the repo (drivelmm_o1_select/data). Generates predictions.jsonl + offline MCQ acc.json. No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_p2d_76_pre.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_p2d_76_pre.sh \
#     && chmod +x ~/run_p2d_76_pre.sh && submit ~/run_p2d_76_pre.sh --gpu-memory 26000
#
# Re-running resumes the answers in OUT_HOME/prune2drive_76_pre; with a complete acc.json there it does nothing.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
CFG="prune2drive_76_pre"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality}"

if grep -qs '"complete": true' "$OUT_HOME/$CFG/acc.json"; then
    echo "=== Done! [$CFG] is already complete in $OUT_HOME/$CFG ==="
    exit 0
fi

WORK_TMP="/tmp/uet_drivelmmo1_p2d76pre_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME/$CFG"
export HF_HOME="$WORK_TMP/hf_cache"

disk() { echo "--- free disk ($1) ---"; df -h "$WORK_TMP" "$OUT_HOME" || true; }
disk start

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

# fetch <kaggle dataset> <directory>: the whole dataset, unpacked (public datasets need no token).
fetch() {
    mkdir -p "$2"
    curl -fL -sS -o "$2.zip" "https://www.kaggle.com/api/v1/datasets/download/$1"
    unzip -oq "$2.zip" -d "$2"
    rm -f "$2.zip"
}

echo "=== 1. Clone repo into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
cd "$WORK_TMP/repo"
SEL_DIR="$WORK_TMP/repo/drivelmm_o1_select/data"
if ! python -c "import sys; from drivelmm_o1_select.config import method_config; method_config(sys.argv[1])" "$CFG" \
    || [ ! -f "$SEL_DIR/$CFG.npz" ] || [ ! -f "$SEL_DIR/${CFG}_stats.json" ]; then
    echo "branch $REPO_BRANCH does not have $CFG and its token file (was it pushed?)" >&2
    exit 2
fi

echo "=== 2. Download Part A cache and the 8B checkpoint ==="
fetch "$CACHE_DATASET" "$WORK_TMP/data/cache"
CACHE_DIR=""
while IFS= read -r manifest; do
    if [ -f "$(dirname "$manifest")/features.f16" ]; then CACHE_DIR="$(dirname "$manifest")"; break; fi
done < <(find "$WORK_TMP/data/cache" -name manifest.json)
if [ -z "$CACHE_DIR" ]; then echo "no manifest.json + features.f16 in the cache download" >&2; exit 2; fi
disk "after cache"

python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
disk "after checkpoint"

{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "config:     $CFG"
    echo "batch_size: $BATCH_SIZE"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/$CFG/run_info.txt"

echo "=== 3. Generate predictions & compute offline MCQ ACC ($CFG) ==="
cp -f "$SEL_DIR/$CFG.npz" "$SEL_DIR/${CFG}_stats.json" "$OUT_HOME/$CFG/"
# Results are written straight into $OUT_HOME, so a killed job resumes where it stopped.
python -m drivelmm_o1_select generate --config "$CFG" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR" \
    --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device cuda:0 --selection "$SEL_DIR"
python -m drivelmm_o1_prune acc --run-dir "$OUT_HOME/$CFG"

echo "=== Done! Results saved in $OUT_HOME/$CFG ==="
