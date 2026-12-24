#!/usr/bin/env bash
# Self-contained single-command RTX 4090 latency benchmark of Prune2Drive (153 tokens, 90% reduction) on DriveLMM-o1 8B
# for `submit`: submit_efficiency.sh with the drivelmm_o1_select.efficiency entry point. base is not measured again, so the
# speedup and FLOPs columns are n/a here; divide by the base row of the earlier efficiency run.
# Usage on the login node (after the branch is pushed to GitHub):
#   curl -fL -o ~/run_drivelmmo1_effp2d.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_efficiency_p2d.sh \
#     && chmod +x ~/run_drivelmmo1_effp2d.sh && submit ~/run_drivelmmo1_effp2d.sh --gpu-memory 22000
# Optional env overrides: CONFIGS, OUT_HOME, CONDA_BIN, REPO_URL, REPO_BRANCH, CACHE_DATASET, EXTRA_ARGS (e.g. "--limit 20").
# Protocol: 1 GPU, batch size 1, BF16, SDPA, warm-up 10, fixed 32 decode steps (EOS ignored), all 4,634 test questions.
# Disk in /tmp: checkpoint ~16 GB + cache zip and features.f16 (~6.8 GB).
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
CONFIGS="${CONFIGS:-prune2drive_153}"
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_eff_p2d}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

WORK_TMP="/tmp/uet_drivelmmo1_$$"
log_disk() {
    echo "--- [DISK $1] $(df -h /tmp | awk 'NR==2{print "tmp_avail="$4" ("$5")"}') | $(df -h "$HOME" | awk 'NR==2{print "home_avail="$4" ("$5")"}') ---"
    du -sh "$WORK_TMP"/* 2>/dev/null || true
}
on_exit() {
    rc=$?
    echo "=== [EXIT rc=$rc] disk snapshot before cleanup ==="
    df -h /tmp "$HOME" 2>/dev/null || true
    du -sh "$WORK_TMP" "$WORK_TMP"/* 2>/dev/null || true
    rm -rf "$WORK_TMP"
}
trap on_exit EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/outputs" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME"
export HF_HOME="$WORK_TMP/hf_cache"
log_disk "start"

# Python 3.10 polyfill for hashlib.file_digest + repo-pinned packages in /tmp only (never installed into rg-lora).
# peft and einops: imported by the checkpoint's vendored model code (drivelmm_o1/remote).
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

echo "=== 1. Clone repo, download the Part A cache and the checkpoint into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/drivelmm_o1_select/efficiency.py" ]; then
    echo "branch $REPO_BRANCH has no drivelmm_o1_select/efficiency.py (was it pushed?)" >&2
    exit 2
fi

curl -fL -sS -o "$WORK_TMP/data/cache.zip" "https://www.kaggle.com/api/v1/datasets/download/$CACHE_DATASET"
mkdir -p "$WORK_TMP/data/cache"
unzip -oq "$WORK_TMP/data/cache.zip" -d "$WORK_TMP/data/cache"
rm -f "$WORK_TMP/data/cache.zip"
CACHE_DIR=""
while IFS= read -r manifest; do
    if [ -f "$(dirname "$manifest")/features.f16" ]; then CACHE_DIR="$(dirname "$manifest")"; break; fi
done < <(find "$WORK_TMP/data/cache" -name manifest.json)
if [ -z "$CACHE_DIR" ]; then echo "no manifest.json + features.f16 in the cache download" >&2; exit 2; fi
log_disk "after_cache"

cd "$WORK_TMP/repo"
python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
log_disk "after_ckpt"

echo "=== 2. Run the efficiency benchmark ($CONFIGS) ==="
OUTPUT_DIR="$WORK_TMP/outputs"
{
    echo "host:      $(hostname)"
    echo "time:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:   $CONFIGS"
    echo "branch:    $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUTPUT_DIR/run_info.txt"

# shellcheck disable=SC2086
python -m drivelmm_o1_select.efficiency --output-dir "$OUTPUT_DIR" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR" \
    --configs $CONFIGS --resume $EXTRA_ARGS

echo "=== 3. Save compact reports to $OUT_HOME ==="
cp -f "$OUTPUT_DIR"/summary.* "$OUTPUT_DIR"/environment.json "$OUTPUT_DIR"/run_info.txt "$OUT_HOME/"
# Per-question records (a few MB), so that other statistics can be computed without measuring again.
cp -f "$OUTPUT_DIR"/efficiency_sample_ids.json "$OUT_HOME/"
for cfg in $CONFIGS; do
    mkdir -p "$OUT_HOME/$cfg"
    cp -f "$OUTPUT_DIR/$cfg/result.json" "$OUTPUT_DIR/$cfg/samples.jsonl" "$OUT_HOME/$cfg/"
done
cat "$OUT_HOME/summary.md"
