#!/usr/bin/env bash
# Self-contained single-command RTX 4090 efficiency benchmark runner for `submit`.
# Usage on login node (after pushing to GitHub):
#   curl -fL -o ~/run_4090.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/internvl2-5-2b-benchmark/scripts/rtx_4090/submit_efficiency.sh && chmod +x ~/run_4090.sh && submit ~/run_4090.sh --gpu-memory 20000
# Optional env overrides: CONFIGS, OUT_HOME, CONDA_BIN, REPO_URL, REPO_BRANCH, ADAPTER_REPO, ADAPTER_REF.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-internvl2-5-2b-benchmark}"
ADAPTER_REPO="${ADAPTER_REPO:-huyvanzzz/internvl2_5-2b-drivelm-lora-ep1}"
ADAPTER_REF="${ADAPTER_REF:-main}"
CONFIGS="${CONFIGS:-base mvpruner_153 fastv_153}"
OUT_HOME="${OUT_HOME:-$HOME/my_internvl/outputs_2000}"

WORK_TMP="/tmp/uet_internvl_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/outputs" "$WORK_TMP/pycompat" "$OUT_HOME"
export HF_HOME="$WORK_TMP/hf_cache"

# Python 3.10 polyfill for hashlib.file_digest + repo-pinned transformers/tokenizers/sentencepiece in /tmp only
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
    transformers==4.46.3 tokenizers==0.20.4 sentencepiece==0.2.1
export PYTHONPATH="$WORK_TMP/pycompat:${PYTHONPATH:-}"

echo "=== 1. Clone repo & download cache + test.jsonl into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"

curl -fL -sS -o "$WORK_TMP/data/cache.zip" \
    "https://www.kaggle.com/api/v1/datasets/download/huynguyn12123/cache-internvl"
mkdir -p "$WORK_TMP/data/projected_cache"
unzip -oq "$WORK_TMP/data/cache.zip" -d "$WORK_TMP/data/projected_cache"
rm -f "$WORK_TMP/data/cache.zip"

python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download('huyvanzzz/prepared_data', 'test.jsonl', repo_type='dataset', revision='main', local_dir='$WORK_TMP/data')
"

echo "=== 2. Run efficiency benchmark ($CONFIGS) ==="
export ADAPTER_REPO
export ADAPTER_REVISION="$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('$ADAPTER_REPO', revision='$ADAPTER_REF').sha)")"
export PROJECTED_CACHE_DIR="$(dirname "$(find "$WORK_TMP/data/projected_cache" -name projected.npy | head -n 1)")"
export PREPARED_FILE="$WORK_TMP/data/test.jsonl"
export SAMPLE_IDS="$WORK_TMP/repo/data/efficiency_sample_ids_2000.json"
export OUTPUT_DIR="$WORK_TMP/outputs"
export CONFIGS

bash "$WORK_TMP/repo/scripts/run_efficiency_4090.sh"

echo "=== 3. Save compact reports (< 5 MB) to $OUT_HOME ==="
cp -f "$OUTPUT_DIR"/summary.* "$OUTPUT_DIR"/environment.json "$OUTPUT_DIR"/run_info.txt "$OUTPUT_DIR"/efficiency_sample_ids.json "$OUT_HOME/"
cat "$OUT_HOME/summary.md"
