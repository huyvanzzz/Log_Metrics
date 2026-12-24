#!/usr/bin/env bash
# Self-contained single-command RTX 4090 quality run of Sum32 / MAP (QCTS) / Prune2Drive on DriveLMM-o1 8B for `submit`.
# Generates predictions.jsonl + offline MCQ acc.json (no efficiency timing, no GPT judge API calls).
#
# Usage on the login node (after pushing branch drivelmm-o1 to GitHub):
#   # 1. Smoke test (10 samples; the reference pass and the token selection still cover the whole split):
#   curl -fL -o ~/run_drivelmmo1_sel.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_select_quality.sh \
#     && chmod +x ~/run_drivelmmo1_sel.sh && LIMIT=10 submit ~/run_drivelmmo1_sel.sh --gpu-memory 22000
#
#   # 2. Full run (all 4,634 questions, 4 configs):
#   submit ~/run_drivelmmo1_sel.sh --gpu-memory 22000
#
# Re-running resumes: every config continues where it stopped, and SEL_DIR keeps the reference attention and the
# selections (delete it to compute them again).
# Optional env overrides: CONFIGS, BATCH_SIZE (default 8), REF_BATCH_SIZE (default 4, reference pass), LIMIT, OUT_HOME, SEL_DIR, CONDA_BIN, REPO_URL, REPO_BRANCH,
# CACHE_DATASET, ATTN_DATASET.
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"
export PATH="$CONDA_BIN:$PATH"

REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
CACHE_DATASET="${CACHE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
ATTN_DATASET="${ATTN_DATASET:-huyhuy12334/drivelmmo1-test}"
CONFIGS="${CONFIGS:-sum32_76 qcts_76 prune2drive_153 prune2drive_76}"
BATCH_SIZE="${BATCH_SIZE:-8}"
# The reference pass runs the unpruned model with the attention capture; 4 is the batch size of the base run's export.
REF_BATCH_SIZE="${REF_BATCH_SIZE:-4}"
LIMIT="${LIMIT:-}"
# A smoke run gets its own folder: a result folder cannot be continued with another number of questions.
OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_quality${LIMIT:+_smoke$LIMIT}}"
SEL_DIR="${SEL_DIR:-$HOME/my_drivelmmo1/selection}"

KNOWN=" sum32_76 qcts_76 prune2drive_153 prune2drive_76 "
for cfg in $CONFIGS; do
    if [[ "$KNOWN" != *" $cfg "* ]]; then
        echo "unknown config: $cfg (choose from:$KNOWN)" >&2
        exit 2
    fi
done

# Configs that still need their token selection (only sum32 / qcts choose tokens offline).
TO_SELECT=""
NEED_REFERENCE=0
for cfg in $CONFIGS; do
    if [[ "$cfg" == sum32_76 || "$cfg" == qcts_76 ]] && [ ! -f "$SEL_DIR/$cfg.npz" ]; then
        TO_SELECT="$TO_SELECT $cfg"
        if [ "$cfg" = qcts_76 ] && [ ! -f "$SEL_DIR/ref_meta.json" ]; then NEED_REFERENCE=1; fi
    fi
done

WORK_TMP="/tmp/uet_drivelmmo1_sel_$$"
trap 'rm -rf "$WORK_TMP"' EXIT

mkdir -p "$WORK_TMP/data/attn" "$WORK_TMP/hf_cache" "$WORK_TMP/pycompat" "$WORK_TMP/ckpt" "$OUT_HOME" "$SEL_DIR"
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

echo "=== 1. Clone repo, download attention, Part A cache and 8B checkpoint into $WORK_TMP ==="
git clone --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$WORK_TMP/repo"
if [ ! -f "$WORK_TMP/repo/drivelmm_o1_select/__main__.py" ]; then
    echo "branch $REPO_BRANCH has no drivelmm_o1_select/ (was it pushed?)" >&2
    exit 2
fi

# The attention export of the base run, file by file (first: fails fast and is the smallest download).
if [ -n "$TO_SELECT" ]; then
    for f in run.json attn_last.npy; do
        curl -fL -sS -o "$WORK_TMP/data/attn/$f" "https://www.kaggle.com/api/v1/datasets/download/$ATTN_DATASET/$f"
    done
    if [ "$(head -c 6 "$WORK_TMP/data/attn/attn_last.npy" | tail -c 5)" != "NUMPY" ]; then
        echo "attn_last.npy from $ATTN_DATASET is not an .npy file" >&2
        exit 2
    fi
    disk "after attention"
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
} 2>&1 | tee "$OUT_HOME/run_info_select.txt"

if [ -n "$TO_SELECT" ]; then
    echo "=== 2. Token selection ($TO_SELECT ) ==="
    if [ "$NEED_REFERENCE" = "1" ]; then
        python -m drivelmm_o1_select reference --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR" \
            --attn "$WORK_TMP/data/attn" --out "$SEL_DIR" --batch-size "$REF_BATCH_SIZE" --device cuda:0
    fi
    for cfg in $TO_SELECT; do
        python -m drivelmm_o1_select select --config "$cfg" --attn "$WORK_TMP/data/attn" --out "$SEL_DIR"
    done
    rm -rf "$WORK_TMP/data/attn"
fi

echo "=== 3. Generate predictions & compute offline MCQ ACC ($CONFIGS) ==="
for cfg in $CONFIGS; do
    mkdir -p "$OUT_HOME/$cfg"
    # Results are written straight into $OUT_HOME, so a killed job resumes where it stopped.
    gen_args=(generate --config "$cfg" --checkpoint-dir "$WORK_TMP/ckpt" --cache-dir "$CACHE_DIR"
              --out "$OUT_HOME" --batch-size "$BATCH_SIZE" --device cuda:0)
    acc_args=(acc --run-dir "$OUT_HOME/$cfg")
    if [[ "$cfg" == sum32_76 || "$cfg" == qcts_76 ]]; then
        gen_args+=(--selection "$SEL_DIR")
        cp -f "$SEL_DIR/$cfg.npz" "$SEL_DIR/${cfg}_stats.json" "$OUT_HOME/$cfg/"
        if [ "$cfg" = qcts_76 ] && [ -f "$SEL_DIR/check.json" ]; then cp -f "$SEL_DIR/check.json" "$OUT_HOME/$cfg/"; fi
    fi
    if [ -n "$LIMIT" ]; then
        gen_args+=(--limit "$LIMIT")
        acc_args+=(--partial)
    fi

    echo "--- [$cfg] generate ---"
    python -m drivelmm_o1_select "${gen_args[@]}"
    echo "--- [$cfg] acc ---"
    python -m drivelmm_o1_prune "${acc_args[@]}"
    echo "--- [$cfg] saved to $OUT_HOME/$cfg ---"
done

echo "=== Done! All results saved under $OUT_HOME ==="
