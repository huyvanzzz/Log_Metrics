#!/usr/bin/env bash
# Self-contained single-command RTX 4090 quality run of Sum32 on the mean attention on DriveLMM-o1 8B for `submit`:
# CONFIG=sum32_mean_qa_76 (default, mean over the question and its options) or sum32_mean_q_76 (question only), summed over
# the 32 layers, top 76. The attention is NOT measured here: it is downloaded from a public Kaggle dataset holding
# attn_mean_qa.npy / attn_mean_q.npy + run.json (written by submit_qcts_mean.sh into ~/my_drivelmmo1/attention_4090_mean/).
# Selects the tokens, generates predictions.jsonl + offline MCQ acc.json.
# No latency, no judge API calls.
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   curl -fL -o ~/run_sum32_mean.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_sum32_mean.sh \
#     && chmod +x ~/run_sum32_mean.sh && ATTN_DATASET=<owner>/<name> submit ~/run_sum32_mean.sh --gpu-memory 22000
# Optional smoke test (10 samples; the selection still covers the whole split and is kept): add LIMIT=10.
#
# Re-running resumes: SEL_DIR keeps the selection (the attention is then not downloaded again), OUT_HOME/<config> the answers.
# sum32_mean_q_76 keeps the tokens of sum32_mean_qa_76 on the open questions: if that run is already finished in OUT_HOME,
# its open answers are copied and only the multiple-choice questions are generated.
# Optional env overrides: CONFIG, BATCH_SIZE (default 8), LIMIT, OUT_HOME, SEL_DIR, CONDA_BIN, REPO_URL, REPO_BRANCH, CACHE_DATASET.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
ATTN_DATASET="${ATTN_DATASET:-}"
CFG="${CONFIG:-sum32_mean_qa_76}"
case "$CFG" in
    sum32_mean_qa_76) KIND=mean_qa ;;
    sum32_mean_q_76) KIND=mean_q ;;
    *) echo "unknown CONFIG: $CFG (choose sum32_mean_qa_76 or sum32_mean_q_76)" >&2; exit 2 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-8}"
LIMIT="${LIMIT:-}"
# A smoke run gets its own folder: a result folder cannot be continued with another number of questions.
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality${LIMIT:+_smoke$LIMIT}}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"

NEED_SELECT=0
if [ ! -f "$SEL_DIR/$CFG.npz" ] || [ ! -f "$SEL_DIR/${CFG}_stats.json" ]; then NEED_SELECT=1; fi
if [ "$NEED_SELECT" = 1 ] && [ -z "$ATTN_DATASET" ]; then
    echo "set ATTN_DATASET=<owner>/<name>, the Kaggle dataset with attn_$KIND.npy and run.json" >&2
    exit 2
fi

WORK_TMP="/tmp/uet_drivelmmo1_summean_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME/$CFG" "$SEL_DIR"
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
if ! grep -q "$CFG" "$WORK_TMP/repo/drivelmm_o1_select/config.py"; then
    echo "branch $REPO_BRANCH has no $CFG (was it pushed?)" >&2
    exit 2
fi
cd "$WORK_TMP/repo"

# Before the cache and the checkpoint, so that a wrong dataset fails early.
if [ "$NEED_SELECT" = 1 ]; then
    echo "=== 2. Token selection from the attention of $ATTN_DATASET ==="
    fetch "$ATTN_DATASET" "$WORK_TMP/data/attn"
    ATTN_DIR=""
    while IFS= read -r file; do
        if [ -f "$(dirname "$file")/run.json" ]; then ATTN_DIR="$(dirname "$file")"; break; fi
    done < <(find "$WORK_TMP/data/attn" -name "attn_$KIND.npy")
    if [ -z "$ATTN_DIR" ]; then
        echo "no folder with attn_$KIND.npy and run.json in $ATTN_DATASET" >&2
        exit 2
    fi
    python -m drivelmm_o1_select select --config "$CFG" --attn "$ATTN_DIR" --out "$SEL_DIR"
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
    echo "configs:    $CFG"
    echo "batch_size: $BATCH_SIZE"
    echo "limit:      ${LIMIT:-full}"
    echo "attention:  ${ATTN_DATASET:-not downloaded, selection reused}"
    echo "branch:     $REPO_BRANCH ($(git -C "$WORK_TMP/repo" rev-parse HEAD 2>/dev/null || echo unknown))"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUT_HOME/run_info_$CFG.txt"

echo "=== 4. Generate predictions & compute offline MCQ ACC ($CFG) ==="
# Results are written straight into $OUT_HOME, so a killed job resumes where it stopped.
gen_args=(generate --config "$CFG" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
          --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device cuda:0 --selection "$SEL_DIR")
acc_args=(acc --run-dir "$OUT_HOME/$CFG")
cp -f "$SEL_DIR/$CFG.npz" "$SEL_DIR/${CFG}_stats.json" "$OUT_HOME/$CFG/"
if [ -n "$LIMIT" ]; then
    gen_args+=(--limit "$LIMIT")
    acc_args+=(--partial)
fi
# acc.json of a full run exists only once every question is answered; `generate` checks the tokens before copying.
QA_DIR="$OUT_HOME/sum32_mean_qa_76"
if [ "$CFG" = sum32_mean_q_76 ] && [ -z "$LIMIT" ] && [ -f "$QA_DIR/acc.json" ]; then
    gen_args+=(--reuse-open "$QA_DIR")
fi
python -m drivelmm_o1_select "${gen_args[@]}"
python -m drivelmm_o1_prune "${acc_args[@]}"

echo "=== Done! Results saved under $OUT_HOME/$CFG ==="
