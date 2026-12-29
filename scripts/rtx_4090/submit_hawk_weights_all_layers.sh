#!/usr/bin/env bash
# HAWK on DriveLMM-o1 8B, for `submit`, on ONE RTX 4090: the measurement of submit_hawk_weights.sh, but the image is hidden from the head
# with the same number in EVERY layer instead of layer 0 only (the paper does not say which layers it ablates). 1,500 TRAIN questions
# (drivelmm_o1_select/data/hawk_calibration.json), each scored
# 33 times: as it is and with one head number blind to the image. No answers are generated, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_hawk_weights_all.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_hawk_weights_all_layers.sh \
#     && chmod +x ~/run_hawk_weights_all.sh && submit ~/run_hawk_weights_all.sh --gpu-memory 26000
#
# Any error stops the job; what was measured before it is kept.
# Results in OUT_DIR (a few MB): losses.jsonl (one line per question; re-running continues), weights.json, run.json,
# resources.json. With a complete weights.json there it does nothing.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
IMAGE_DATASET="${IMAGE_DATASET:-huynguyn12123/image-drivelm}"
TRAIN_URL="https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1/resolve/main/DriveLMMo1_TRAIN.json"
LIMIT="${LIMIT:-}"
OUT_DIR="${OUT_DIR:-$HOME/my_drivelmmo1/hawk_weights_all_layers}"

if grep -qs '"complete": true' "$OUT_DIR/weights.json"; then
    echo "=== Done! The weights are already complete in $OUT_DIR ==="
    exit 0
fi

WORK_TMP="/tmp/uet_drivelmmo1_hawkwa_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_DIR"
export HF_HOME="$WORK_TMP/hf_cache"

disk() { echo "--- free disk ($1) ---"; df -h "$WORK_TMP" "$OUT_DIR" || true; }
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

echo "=== 1. Clone repo into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
cd "$WORK_TMP/repo"
if ! python -c "from drivelmm_o1_select.hawk_weights import BLIND; BLIND['all']"; then
    echo "branch $REPO_BRANCH does not have the HAWK measurement over all layers (was it pushed?)" >&2
    exit 2
fi

echo "=== 2. Download the train questions, the images (3.5 GB, read inside the zip) and the 8B checkpoint ==="
curl -fL -sS -o "$WORK_TMP/data/train.json" "$TRAIN_URL"
curl -fL -sS -o "$WORK_TMP/data/images.zip" "https://www.kaggle.com/api/v1/datasets/download/$IMAGE_DATASET"
python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
disk "after downloads"

{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "limit:      ${LIMIT:-full}"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_DIR/run_info.txt"

echo "=== 3. Measure the head weights ==="
args=(hawk-measure --checkpoint-dir "$WORK_TMP/ckpt" --images-zip "$WORK_TMP/data/images.zip" --train-json "$WORK_TMP/data/train.json"
      --out "$OUT_DIR" --device cuda:0 --blind-layers all)
if [ -n "$LIMIT" ]; then args+=(--limit "$LIMIT"); fi
python -m drivelmm_o1_select "${args[@]}"

echo "=== Done! Results saved in $OUT_DIR ==="
