#!/usr/bin/env bash
# Self-contained RTX 4090 latency benchmark of HAWK 153 (head weights measured over all layers) and then PruneSID-Dyn 153 on
# DriveLMM-o1 8B, one job on one GPU, for `submit`. Same protocol as submit_efficiency.sh; base is not measured again, so the speedup
# and FLOPs columns are n/a here: divide by the base row of the earlier efficiency run.
# Usage on the login node (after the branch is pushed to GitHub):
#   curl -fL -o ~/run_lat_hawk_sid.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_efficiency_hawk_prunesid.sh \
#     && chmod +x ~/run_lat_hawk_sid.sh && submit ~/run_lat_hawk_sid.sh --gpu-memory 22000
# The job stops with exit code 3, before any download, when the GPU is already in use: submit it again later.
# Results are written straight to ~/my_drivelmmo1/outputs_eff_hawk_prunesid; submitting again skips a finished config.
# Protocol: 1 GPU, batch size 1, BF16, SDPA, warm-up 10, fixed 32 decode steps (EOS ignored), all 4,634 test questions.
# Disk in /tmp: checkpoint ~16 GB + cache zip and features.f16 (~6.8 GB).
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"
REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
OUT_HOME="$HOME/my_drivelmmo1/outputs_eff_hawk_prunesid"
CONFIGS="hawk_all_153 prunesid_dyn_153"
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

WORK_TMP="/tmp/uet_drivelmmo1_$$"
trap 'rm -rf "$WORK_TMP"' EXIT
mkdir -p "$WORK_TMP/data/cache" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME"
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

echo "=== 1. Clone the repo, check the timer, download the Part A cache and the checkpoint into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/drivelmm_o1_select/baseline_efficiency.py" ]; then
    echo "branch $REPO_BRANCH has no drivelmm_o1_select/baseline_efficiency.py (was it pushed?)" >&2
    exit 2
fi
cd "$WORK_TMP/repo"
INFO="$OUT_HOME/run_info_$(date -u +%Y%m%dT%H%M%SZ).txt"      # one per job, so a resumed run keeps the card of every part
state() {
    echo "--- $1: $(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
    echo "CPU load: $(cat /proc/loadavg 2>/dev/null || echo unknown), cores: $(nproc 2>/dev/null || echo unknown)"
    nvidia-smi -i "$GPU" --query-gpu=pci.bus_id,name,clocks.sm,temperature.gpu,power.draw --format=csv,noheader || true
}
{
    echo "host:    $(hostname)"
    echo "configs: $CONFIGS"
    echo "branch:  $REPO_BRANCH ($(git rev-parse HEAD))"
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'threads', torch.get_num_threads())"
    python -c "from drivelmm_o1_efficiency.metrics import make_clock; from drivelmm_o1_select.baseline_efficiency import check_clock; print('timer: 25 ms of CPU work read as %.2f ms' % check_clock(make_clock('cuda:0')))"
} 2>&1 | tee "$INFO"

curl -fL -sS -o "$WORK_TMP/data/cache.zip" "https://www.kaggle.com/api/v1/datasets/download/$CACHE_DATASET"
unzip -oq "$WORK_TMP/data/cache.zip" -d "$WORK_TMP/data/cache"
rm -f "$WORK_TMP/data/cache.zip"
CACHE_DIR=""
while IFS= read -r manifest; do
    if [ -f "$(dirname "$manifest")/features.f16" ]; then CACHE_DIR="$(dirname "$manifest")"; break; fi
done < <(find "$WORK_TMP/data/cache" -name manifest.json)
if [ -z "$CACHE_DIR" ]; then echo "no manifest.json + features.f16 in the cache download" >&2; exit 2; fi
python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"

echo "=== 2. Measure $CONFIGS ==="
state "before" 2>&1 | tee -a "$INFO"
rc=0
# shellcheck disable=SC2086
python -m drivelmm_o1_select.efficiency --output-dir "$OUT_HOME" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR" \
    --configs $CONFIGS --resume || rc=$?
state "after (exit code $rc)" 2>&1 | tee -a "$INFO"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi

echo "=== 3. Done: $OUT_HOME ==="
cat "$OUT_HOME/summary.md"
