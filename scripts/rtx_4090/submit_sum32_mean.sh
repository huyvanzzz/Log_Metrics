#!/usr/bin/env bash
# Self-contained single-command RTX 4090 quality run of Sum32 on the mean attention on DriveLMM-o1 8B for `submit`:
# sum32_mean_qa_76 (mean over the question and its options), then sum32_mean_q_76 (question only); the attention is summed
# over the 32 layers, top 76. It is NOT measured here: it is downloaded from the public Kaggle dataset ATTN_DATASET below
# (attn_mean_qa.npy, attn_mean_q.npy, run.json, written by submit_qcts_mean.sh into ~/my_drivelmmo1/attention_4090_mean/).
# Selects the tokens, generates predictions.jsonl + offline MCQ acc.json. No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_sum32_mean.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_sum32_mean.sh \
#     && chmod +x ~/run_sum32_mean.sh && submit ~/run_sum32_mean.sh --gpu-memory 22000
#
# Re-running resumes: SEL_DIR keeps the selections (the attention is then not downloaded again), OUT_HOME/<config> the answers.
# Both configs keep the same tokens on the open questions, so sum32_mean_q_76 copies those answers from the finished
# sum32_mean_qa_76 and generates only the multiple-choice questions.
# Optional env overrides: CONFIGS, ATTN_DATASET, BATCH_SIZE (default 8), LIMIT, OUT_HOME, SEL_DIR, CONDA_BIN, REPO_URL,
# REPO_BRANCH, CACHE_DATASET.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
ATTN_DATASET="${ATTN_DATASET:-huynguyn12123/attn-mean-2b}"
CONFIGS="${CONFIGS:-sum32_mean_qa_76 sum32_mean_q_76}"     # in this order: the second reuses the first
BATCH_SIZE="${BATCH_SIZE:-8}"
LIMIT="${LIMIT:-}"
# A smoke run gets its own folder: a result folder cannot be continued with another number of questions.
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality${LIMIT:+_smoke$LIMIT}}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"

for cfg in $CONFIGS; do
    case "$cfg" in
        sum32_mean_qa_76|sum32_mean_q_76) ;;
        *) echo "unknown config: $cfg (choose sum32_mean_qa_76 or sum32_mean_q_76)" >&2; exit 2 ;;
    esac
done

# Configs that still need their token selection.
TO_SELECT=""
for cfg in $CONFIGS; do
    if [ ! -f "$SEL_DIR/$cfg.npz" ] || [ ! -f "$SEL_DIR/${cfg}_stats.json" ]; then TO_SELECT="$TO_SELECT $cfg"; fi
done

WORK_TMP="/tmp/uet_drivelmmo1_summean_$$"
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
for cfg in $CONFIGS; do
    if ! grep -q "$cfg" "$WORK_TMP/repo/drivelmm_o1_select/config.py"; then
        echo "branch $REPO_BRANCH has no $cfg (was it pushed?)" >&2
        exit 2
    fi
done
cd "$WORK_TMP/repo"

# Before the cache and the checkpoint, so that a wrong dataset fails early.
if [ -n "$TO_SELECT" ]; then
    echo "=== 2. Token selection ($TO_SELECT ) from the attention of $ATTN_DATASET ==="
    fetch "$ATTN_DATASET" "$WORK_TMP/data/attn"
    meta="$(find "$WORK_TMP/data/attn" -name run.json | head -n 1)"
    ATTN_DIR="${meta%/run.json}"
    for cfg in $TO_SELECT; do
        kind="${cfg#sum32_}"; kind="${kind%_76}"
        if [ -z "$meta" ] || [ ! -f "$ATTN_DIR/attn_$kind.npy" ]; then
            echo "no folder with attn_$kind.npy and run.json in $ATTN_DATASET" >&2
            exit 2
        fi
    done
    for cfg in $TO_SELECT; do
        python -m drivelmm_o1_select select --config "$cfg" --attn "$ATTN_DIR" --out "$SEL_DIR"
    done
    rm -rf "$WORK_TMP/data/attn"
    disk "after selection"
fi

echo "=== 3. Download Part A cache and 8B checkpoint ==="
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
    echo "configs:    $CONFIGS"
    echo "batch_size: $BATCH_SIZE"
    echo "limit:      ${LIMIT:-full}"
    echo "attention:  $ATTN_DATASET"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/run_info_sum32_mean.txt"

echo "=== 4. Generate predictions & compute offline MCQ ACC ($CONFIGS) ==="
for cfg in $CONFIGS; do
    mkdir -p "$OUT_HOME/$cfg"
    # Results are written straight into $OUT_HOME, so a killed job resumes where it stopped.
    gen_args=(generate --config "$cfg" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
              --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device cuda:0 --selection "$SEL_DIR")
    acc_args=(acc --run-dir "$OUT_HOME/$cfg")
    cp -f "$SEL_DIR/$cfg.npz" "$SEL_DIR/${cfg}_stats.json" "$OUT_HOME/$cfg/"
    if [ -n "$LIMIT" ]; then
        gen_args+=(--limit "$LIMIT")
        acc_args+=(--partial)
    fi
    # acc.json of a full run exists only once every question is answered; `generate` checks the tokens before copying.
    QA_DIR="$OUT_HOME/sum32_mean_qa_76"
    if [ "$cfg" = sum32_mean_q_76 ] && [ -z "$LIMIT" ] && [ -f "$QA_DIR/acc.json" ]; then
        gen_args+=(--reuse-open "$QA_DIR")
    fi

    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_select "${gen_args[@]}"
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune "${acc_args[@]}"
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
done

echo "=== Done! All results saved under $OUT_HOME ==="
