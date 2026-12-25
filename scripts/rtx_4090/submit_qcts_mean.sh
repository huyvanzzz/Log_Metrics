#!/usr/bin/env bash
# Self-contained single-command RTX 4090 quality run of MAP (QCTS) with the attention averaged over the question tokens on
# DriveLMM-o1 8B for `submit`: qcts_mean_q_76 (question only) and qcts_mean_qa_76 (question + options).
# Measures the attention, selects the tokens, generates predictions.jsonl + offline MCQ acc.json. No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_drivelmmo1_qmean.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_qcts_mean.sh \
#     && chmod +x ~/run_drivelmmo1_qmean.sh && submit ~/run_drivelmmo1_qmean.sh --gpu-memory 22000
# Optional smoke test (10 samples; the attention pass still covers the whole split and is kept): LIMIT=10 submit ... as above.
#
# Re-running resumes: ATTN_DIR keeps the attention (~1.8 GB), SEL_DIR the selections, OUT_HOME/<config> the answers.
# qcts_mean_qa_76 keeps the same tokens as qcts_mean_q_76 on the open questions, so it copies those answers and generates
# only the multiple-choice questions.
# Optional env overrides: BATCH_SIZE (default 8), REF_BATCH_SIZE (default 4, attention passes), LIMIT, OUT_HOME, SEL_DIR, ATTN_DIR,
# CONDA_BIN, REPO_URL, REPO_BRANCH, CACHE_DATASET.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
CONFIGS="qcts_mean_q_76 qcts_mean_qa_76"            # in this order: the second reuses the first
BATCH_SIZE="${BATCH_SIZE:-8}"
REF_BATCH_SIZE="${REF_BATCH_SIZE:-4}"
LIMIT="${LIMIT:-}"
# A smoke run gets its own folder: a result folder cannot be continued with another number of questions.
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality${LIMIT:+_smoke$LIMIT}}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"
ATTN_DIR="${ATTN_DIR:-$HOME/my_drivelmmo1/attention_4090_mean}"

WORK_TMP="/tmp/uet_drivelmmo1_qmean_$$"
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

echo "=== 1. Clone repo, download Part A cache and 8B checkpoint into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/drivelmm_o1_select/question_mean.py" ]; then
    echo "branch $REPO_BRANCH has no drivelmm_o1_select/question_mean.py (was it pushed?)" >&2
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
disk "after cache"

cd "$WORK_TMP/repo"
python -c "from drivelmm_o1.sources import download_full; download_full('$WORK_TMP/ckpt')"
disk "after checkpoint"

{
    echo "host:       $(hostname)"
    echo "time:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:    $CONFIGS"
    echo "batch_size: $BATCH_SIZE"
    echo "ref_batch:  $REF_BATCH_SIZE"
    echo "limit:      ${LIMIT:-full}"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/run_info_qcts_mean.txt"

echo "=== 2. Question-token attention and token selection ==="
# Both markers are written last, once every question / frame is measured.
if [ ! -f "$ATTN_DIR/run.json" ] || [ ! -f "$ATTN_DIR/ref_meta_mean.json" ]; then
    python -m drivelmm_o1_select question-mean --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR" \
        --out "$ATTN_DIR" --batch-size "$REF_BATCH_SIZE" --device cuda:0
    disk "after question attention"
fi
for cfg in $CONFIGS; do
    if [ ! -f "$SEL_DIR/$cfg.npz" ] || [ ! -f "$SEL_DIR/${cfg}_stats.json" ]; then
        python -m drivelmm_o1_select select --config "$cfg" --attn "$ATTN_DIR" --out "$SEL_DIR"
    fi
done

echo "=== 3. Generate predictions & compute offline MCQ ACC ($CONFIGS) ==="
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
    if [ "$cfg" = qcts_mean_qa_76 ]; then
        gen_args+=(--reuse-open "$OUT_HOME/qcts_mean_q_76")
    fi

    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_select "${gen_args[@]}"
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune "${acc_args[@]}"
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
done

echo "=== Done! All results saved under $OUT_HOME ==="
