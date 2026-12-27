#!/usr/bin/env bash
# Self-contained single-command RTX 4090 latency benchmark on InternVL2.5-2B for `submit`: prune2drive_153,
# prune2drive_93 and mvpruner_l16_153 (200 -> 60 tokens), one after the other on one GPU, on the same 2,000 questions
# and with the same protocol as submit_efficiency.sh. base is not measured, so Speedup and FLOPs (%) are n/a here;
# divide by the base row of the earlier efficiency run.
# Usage on the login node (after pushing to GitHub):
#   curl -fL -o ~/run_latency_153.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/internvl2-5-2b-benchmark/scripts/rtx_4090/submit_latency_153.sh \
#     && chmod +x ~/run_latency_153.sh && submit ~/run_latency_153.sh --gpu-memory 22000
# The job stops with exit code 3, before any download, when the GPU is already in use: submit it again later.
# Optional env overrides: OUT_HOME, CONDA_BIN, REPO_URL, REPO_BRANCH, ADAPTER_REPO, ADAPTER_REF.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-internvl2-5-2b-benchmark}"
ADAPTER_REPO="${ADAPTER_REPO:-huyvanzzz/internvl2_5-2b-drivelm-lora-ep1}"
ADAPTER_REF="${ADAPTER_REF:-main}"
OUT_HOME="${OUT_HOME:-$HOME/my_internvl/outputs_latency_153}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
GPU="${CUDA_VISIBLE_DEVICES%%,*}"
MAX_IDLE_UTIL=10          # percent; an idle GPU of this server reads 0, a shared one read 99

echo "=== 0. Check that nobody else is using the GPU ==="
for _ in 1 2 3 4 5; do
    # HAMi mixes its own log lines into the output, so only a line that is a plain number counts.
    util="$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
            | grep -E '^[[:space:]]*[0-9]+[[:space:]]*$' | tail -n 1 | tr -d '[:space:]' || true)"
    if [ -z "$util" ]; then
        echo "STOP: cannot read the GPU utilization, so an idle GPU cannot be confirmed" >&2
        exit 3
    fi
    echo "GPU utilization: $util %"
    if [ "$util" -ge "$MAX_IDLE_UTIL" ]; then
        echo "STOP: the GPU is in use ($util %), latency would be wrong. Submit again when it is idle." >&2
        exit 3
    fi
    sleep 1
done

WORK_TMP="/tmp/uet_internvl_lat153_$$"
OUTPUT_DIR="$WORK_TMP/outputs"
LOGGER=""

# Runs at every exit, so configurations that finished are kept when a later one fails.
finish() {
    if [ -n "$LOGGER" ]; then kill "$LOGGER" 2>/dev/null || true; fi
    if [ -f "$OUTPUT_DIR/run_info.txt" ]; then
        # Results of an earlier job are moved aside, never mixed with or replaced by these.
        if [ -e "$OUT_HOME" ]; then mv "$OUT_HOME" "${OUT_HOME}_old_$(date -u +%Y%m%dT%H%M%SZ)" || true; fi
        mkdir -p "$OUT_HOME"
        for f in "$OUTPUT_DIR"/summary.* "$OUTPUT_DIR"/environment.json "$OUTPUT_DIR"/run_info.txt \
                 "$OUTPUT_DIR"/gpu_log.csv "$OUTPUT_DIR"/efficiency_sample_ids.json; do
            if [ -f "$f" ]; then cp -f "$f" "$OUT_HOME/" || true; fi
        done
        for f in "$OUTPUT_DIR"/*/result.json; do
            if [ -f "$f" ]; then
                name="$(basename "$(dirname "$f")")"
                mkdir -p "$OUT_HOME/$name"
                cp -f "$f" "$OUTPUT_DIR/$name/samples.jsonl" "$OUT_HOME/$name/" || true
            fi
        done
        echo "Results saved to $OUT_HOME"
    fi
    rm -rf "$WORK_TMP"
}
trap finish EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$OUTPUT_DIR" "$WORK_TMP/pycompat"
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

echo "=== 1. Clone repo & download cache + test.jsonl into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/internvl_latency_153/__main__.py" ]; then
    echo "branch $REPO_BRANCH has no internvl_latency_153 (was it pushed?)" >&2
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

echo "=== 2. Run the latency benchmark ==="
ADAPTER_REVISION="$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('$ADAPTER_REPO', revision='$ADAPTER_REF').sha)")"
PROJECTED_CACHE_DIR="$(dirname "$(find "$WORK_TMP/data/projected_cache" -name projected.npy | head -n 1)")"

cd "$WORK_TMP/repo"
{
    echo "host:      $(hostname)"
    echo "time:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "branch:    $REPO_BRANCH ($(git rev-parse HEAD))"
    echo "adapter:   $ADAPTER_REPO ($ADAPTER_REVISION)"
    echo "GPU limits set for this job:"
    env | grep -E '^(CUDA_|GPU_CORE)' | sort || true
    echo "--- nvidia-smi (before) ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python3 --version
    python3 -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUTPUT_DIR/run_info.txt"

# GPU state every 10 seconds, to find slow stretches afterwards. A failing query never stops the job.
FIELDS="timestamp,pci.bus_id,utilization.gpu,clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"
echo "$FIELDS" > "$OUTPUT_DIR/gpu_log.csv"
while true; do
    nvidia-smi -i "$GPU" --query-gpu="$FIELDS" --format=csv,noheader 2>/dev/null | grep -v HAMI || true
    sleep 10
done >> "$OUTPUT_DIR/gpu_log.csv" &
LOGGER=$!

python3 -m internvl_latency_153 --output-dir "$OUTPUT_DIR" --projected-cache-dir "$PROJECTED_CACHE_DIR" \
    --prepared-file "$WORK_TMP/data/test.jsonl" --sample-ids "$WORK_TMP/repo/data/efficiency_sample_ids_2000.json" \
    --adapter-repo "$ADAPTER_REPO" --adapter-revision "$ADAPTER_REVISION" --decode-steps 32

{
    echo "--- nvidia-smi (after) ---"
    nvidia-smi || echo "nvidia-smi unavailable"
} 2>&1 | tee -a "$OUTPUT_DIR/run_info.txt"

echo "=== 3. Done ==="
cat "$OUTPUT_DIR/summary.md"
