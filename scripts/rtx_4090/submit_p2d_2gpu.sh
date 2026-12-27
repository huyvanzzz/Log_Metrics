#!/usr/bin/env bash
# Self-contained single-command quality run of three Prune2Drive configs on DriveLMM-o1 8B for `submit`, one job on TWO RTX 4090:
#   first GPU : tfps_pre_76 (T-FPS before the LLM), then prune2drive_30 (95% pruned on average over the layers)
#   second GPU: prune2drive_109 (90% pruned on average over the layers)
# The feature cache and the checkpoint are downloaded once and shared by both GPUs.
# Selects the tokens, generates predictions.jsonl + offline MCQ acc.json. No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_p2d_2gpu.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_p2d_2gpu.sh \
#     && chmod +x ~/run_p2d_2gpu.sh && submit ~/run_p2d_2gpu.sh --gpu-memory 26000 --gpus 2
#
# Re-running resumes: SEL_DIR keeps the selection, OUT_HOME/<config> the answers. Logs: OUT_HOME/log_p2d_gpu{0,1}.txt and the job output.
# A failing config does not stop the others; the job then ends with an error that names it.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
PRE="tfps_pre_76"                                   # the only config that chooses its tokens offline
LANE0="$PRE prune2drive_30"
LANE1="prune2drive_109"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"

WORK_TMP="/tmp/uet_drivelmmo1_p2d2gpu_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME" "$SEL_DIR"
export HF_HOME="$WORK_TMP/hf_cache"

disk() { echo "--- free disk ($1) ---"; df -h "$WORK_TMP" "$OUT_HOME" || true; }
disk start

echo "=== 0. Check the two GPUs ==="
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#GPUS[@]}" -lt 2 ]; then
    # The server presets CUDA_VISIBLE_DEVICES=0 in every job; nvidia-smi lists the cards the job was really given.
    mapfile -t GPUS < <(nvidia-smi -L | sed -n 's/^GPU \([0-9][0-9]*\):.*/\1/p')
fi
if [ "${#GPUS[@]}" -lt 2 ]; then
    echo "two GPUs are needed, the job was given ${#GPUS[@]} (submit with --gpus 2)" >&2
    exit 2
fi
# Both processes see both cards and use cuda:0 / cuda:1. HAMi (the GPU sharing layer of the server) counts the memory by card
# number: with one visible card each, both would be "card 0" and share a single limit.
export CUDA_VISIBLE_DEVICES="${GPUS[0]},${GPUS[1]}"
# Try exactly that before the downloads: both cards hold memory at the same time, together more than the limit of one.
cat << 'PROBE' > "$WORK_TMP/probe.py"
import sys
import time
from pathlib import Path

import torch

HELD = 16 * 2 ** 30
index, folder = int(sys.argv[1]), Path(sys.argv[2])
device = f'cuda:{index}'
memory = torch.empty(HELD, dtype=torch.uint8, device=device)
x = torch.ones(512, 512, device=device)
assert float((x @ x).sum()) == 512 ** 3
(folder / f'probe{index}').touch()
deadline = time.time() + 120
while not (folder / f'probe{1 - index}').exists():
    if time.time() > deadline:
        sys.exit(f'GPU {1 - index} did not get its memory while GPU {index} held its own')
    time.sleep(0.2)
print(f'GPU {index}: {torch.cuda.get_device_name(index)}, 16 GiB held together with the other card')
PROBE
PROBES=()
for index in 0 1; do
    python "$WORK_TMP/probe.py" "$index" "$WORK_TMP" &
    PROBES+=("$!")
done
PROBE_OK=1
for pid in "${PROBES[@]}"; do wait "$pid" || PROBE_OK=0; done
if [ "$PROBE_OK" = 0 ]; then
    echo "the two GPUs cannot be used at the same time: device or memory error above; nothing was downloaded" >&2
    exit 2
fi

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
if ! python -c "import sys; from drivelmm_o1_select.config import method_config; [method_config(name) for name in sys.argv[1:]]" $LANE0 $LANE1; then
    echo "branch $REPO_BRANCH does not have all of: $LANE0 $LANE1 (was it pushed?)" >&2
    exit 2
fi

echo "=== 2. Download Part A cache, select the tokens of $PRE, download the 8B checkpoint ==="
fetch "$CACHE_DATASET" "$WORK_TMP/data/cache"
CACHE_DIR=""
while IFS= read -r manifest; do
    if [ -f "$(dirname "$manifest")/features.f16" ]; then CACHE_DIR="$(dirname "$manifest")"; break; fi
done < <(find "$WORK_TMP/data/cache" -name manifest.json)
if [ -z "$CACHE_DIR" ]; then echo "no manifest.json + features.f16 in the cache download" >&2; exit 2; fi
disk "after cache"

if [ ! -f "$SEL_DIR/$PRE.npz" ] || [ ! -f "$SEL_DIR/${PRE}_stats.json" ]; then
    python -m drivelmm_o1_select select --config "$PRE" --cache-dir "$CACHE_DIR" --out "$SEL_DIR"
fi

python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
disk "after checkpoint"

{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "GPU ${GPUS[0]}:      $LANE0"
    echo "GPU ${GPUS[1]}:      $LANE1"
    echo "batch_size: $BATCH_SIZE"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
} 2>&1 | tee "$OUT_HOME/run_info_p2d_2gpu.txt"

# run_config <config> <device>: answers + ACC, written straight into $OUT_HOME, so a killed job resumes where it stopped.
run_config() {
    local cfg="$1" device="$2"
    local gen_args=(generate --config "$cfg" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
                    --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device "$device")
    mkdir -p "$OUT_HOME/$cfg" || return 1
    if [ "$cfg" = "$PRE" ]; then
        gen_args+=(--selection "$SEL_DIR")
        cp -f "$SEL_DIR/$cfg.npz" "$SEL_DIR/${cfg}_stats.json" "$OUT_HOME/$cfg/" || return 1
    fi
    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_select "${gen_args[@]}" || return 1
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune acc --run-dir "$OUT_HOME/$cfg" || return 1
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
}

# lane <number> <configs...>: the configs one after the other on cuda:<number>; finished ones are listed in $WORK_TMP/finished.
lane() {
    local number="$1" cfg
    shift
    for cfg in "$@"; do
        if run_config "$cfg" "cuda:$number"; then echo "$cfg" >> "$WORK_TMP/finished"; else echo "--- [$cfg] FAILED ---"; fi
    done 2>&1 | tee -a "$OUT_HOME/log_p2d_gpu$number.txt" | sed -u "s/^/[gpu$number] /"
}

echo "=== 3. Generate predictions & compute offline MCQ ACC on both GPUs ==="
touch "$WORK_TMP/finished"
lane 0 $LANE0 &
PID0=$!
lane 1 $LANE1 &
PID1=$!
wait "$PID0" || true
wait "$PID1" || true

FAILED=""
for cfg in $LANE0 $LANE1; do
    if ! grep -qx "$cfg" "$WORK_TMP/finished"; then FAILED="$FAILED $cfg"; fi
done
if [ -n "$FAILED" ]; then
    echo "FAILED:$FAILED (see $OUT_HOME/log_p2d_gpu*.txt; submit again to continue)" >&2
    exit 1
fi
echo "=== Done! All results saved under $OUT_HOME ==="
