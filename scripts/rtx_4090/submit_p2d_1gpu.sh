#!/usr/bin/env bash
# Self-contained single-command quality run of three Prune2Drive configs on DriveLMM-o1 8B for `submit`, on ONE RTX 4090, one after
# the other: tfps_pre_76 (T-FPS before the LLM), prune2drive_30 and prune2drive_109 (95% / 90% pruned on average over the layers).
# Selects the tokens, generates predictions.jsonl + offline MCQ acc.json. No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_p2d_1gpu.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_p2d_1gpu.sh \
#     && chmod +x ~/run_p2d_1gpu.sh && submit ~/run_p2d_1gpu.sh --gpu-memory 26000
#
# Re-running resumes: SEL_DIR keeps the selection, OUT_HOME/<config> the answers; a config with a complete acc.json is skipped.
# Do not run it together with submit_p2d_2gpu.sh: both write the same result folders.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
PRE="tfps_pre_76"                                   # the only config that chooses its tokens offline
CONFIGS="$PRE prune2drive_30 prune2drive_109"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"

TODO=""
for cfg in $CONFIGS; do
    if grep -qs '"complete": true' "$OUT_HOME/$cfg/acc.json"; then
        echo "--- [$cfg] already complete, skipped ---"
    else
        TODO="$TODO $cfg"
    fi
done
if [ -z "$TODO" ]; then echo "=== Done! Nothing left to run ==="; exit 0; fi

WORK_TMP="/tmp/uet_drivelmmo1_p2d1gpu_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME" "$SEL_DIR"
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
if ! python -c "import sys; from drivelmm_o1_select.config import method_config; [method_config(name) for name in sys.argv[1:]]" $CONFIGS; then
    echo "branch $REPO_BRANCH does not have all of: $CONFIGS (was it pushed?)" >&2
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

case "$TODO " in
    *" $PRE "*)
        if [ ! -f "$SEL_DIR/$PRE.npz" ] || [ ! -f "$SEL_DIR/${PRE}_stats.json" ]; then
            python -m drivelmm_o1_select select --config "$PRE" --cache-dir "$CACHE_DIR" --out "$SEL_DIR"
        fi
        ;;
esac

python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
disk "after checkpoint"

{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:   $TODO"
    echo "batch_size: $BATCH_SIZE"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/run_info_p2d_1gpu.txt"

echo "=== 3. Generate predictions & compute offline MCQ ACC ($TODO ) ==="
for cfg in $TODO; do
    mkdir -p "$OUT_HOME/$cfg"
    # Results are written straight into $OUT_HOME, so a killed job resumes where it stopped.
    gen_args=(generate --config "$cfg" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
              --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device cuda:0)
    if [ "$cfg" = "$PRE" ]; then
        gen_args+=(--selection "$SEL_DIR")
        cp -f "$SEL_DIR/$cfg.npz" "$SEL_DIR/${cfg}_stats.json" "$OUT_HOME/$cfg/"
    fi
    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_select "${gen_args[@]}"
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune acc --run-dir "$OUT_HOME/$cfg"
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
done

echo "=== Done! All results saved under $OUT_HOME ==="
