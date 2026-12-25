#!/usr/bin/env bash
# Self-contained single-command RTX 4090 latency benchmark of Prune2Drive (153 visual tokens) on InternVL2.5-2B for
# `submit`: submit_efficiency.sh with the internvl_prune2drive entry point, on the same 2,000 questions. base is not
# measured again, so Speedup and FLOPs (%) are n/a here; divide by the base row of the earlier efficiency run.
# Usage on the login node (after pushing to GitHub):
#   curl -fL -o ~/run_p2d.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/internvl2-5-2b-benchmark/scripts/rtx_4090/submit_efficiency_p2d.sh \
#     && chmod +x ~/run_p2d.sh && submit ~/run_p2d.sh --gpu-memory 22000
# Optional env overrides: OUT_HOME, CONDA_BIN, REPO_URL, REPO_BRANCH, ADAPTER_REPO, ADAPTER_REF.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-internvl2-5-2b-benchmark}"
ADAPTER_REPO="${ADAPTER_REPO:-huyvanzzz/internvl2_5-2b-drivelm-lora-ep1}"
ADAPTER_REF="${ADAPTER_REF:-main}"
OUT_HOME="${OUT_HOME:-$HOME/my_internvl/outputs_p2d}"
CONFIG=prune2drive_153

WORK_TMP="/tmp/uet_internvl_p2d_$$"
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
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== 1. Clone repo & download cache + test.jsonl into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/internvl_prune2drive/__main__.py" ]; then
    echo "branch $REPO_BRANCH has no internvl_prune2drive (was it pushed?)" >&2
    exit 2
fi

curl -fL -sS -o "$WORK_TMP/data/cache.zip" \
    "https://www.kaggle.com/api/v1/datasets/download/huynguyn12123/cache-internvl"
mkdir -p "$WORK_TMP/data/projected_cache"
unzip -oq "$WORK_TMP/data/cache.zip" -d "$WORK_TMP/data/projected_cache"
rm -f "$WORK_TMP/data/cache.zip"

python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download('huyvanzzz/prepared_data', 'test.jsonl', repo_type='dataset', revision='main', local_dir='$WORK_TMP/data')
"

echo "=== 2. Run the efficiency benchmark ($CONFIG) ==="
ADAPTER_REVISION="$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('$ADAPTER_REPO', revision='$ADAPTER_REF').sha)")"
PROJECTED_CACHE_DIR="$(dirname "$(find "$WORK_TMP/data/projected_cache" -name projected.npy | head -n 1)")"
OUTPUT_DIR="$WORK_TMP/outputs"

cd "$WORK_TMP/repo"
{
    echo "host:      $(hostname)"
    echo "time:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:   $CONFIG"
    echo "branch:    $REPO_BRANCH ($(git rev-parse HEAD))"
    echo "--- nvidia-smi (before) ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python3 --version
    python3 -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUTPUT_DIR/run_info.txt"

python3 -m internvl_prune2drive --output-dir "$OUTPUT_DIR" --projected-cache-dir "$PROJECTED_CACHE_DIR" \
    --prepared-file "$WORK_TMP/data/test.jsonl" --sample-ids "$WORK_TMP/repo/data/efficiency_sample_ids_2000.json" \
    --adapter-repo "$ADAPTER_REPO" --adapter-revision "$ADAPTER_REVISION" --decode-steps 32 --resume

{
    echo "--- nvidia-smi (after) ---"
    nvidia-smi || echo "nvidia-smi unavailable"
} 2>&1 | tee -a "$OUTPUT_DIR/run_info.txt"

echo "=== 3. Save compact reports to $OUT_HOME ==="
mkdir -p "$OUT_HOME/$CONFIG"
cp -f "$OUTPUT_DIR"/summary.* "$OUTPUT_DIR"/environment.json "$OUTPUT_DIR"/run_info.txt "$OUTPUT_DIR"/efficiency_sample_ids.json "$OUT_HOME/"
cp -f "$OUTPUT_DIR/$CONFIG/result.json" "$OUTPUT_DIR/$CONFIG/samples.jsonl" "$OUT_HOME/$CONFIG/"
cat "$OUT_HOME/summary.md"
