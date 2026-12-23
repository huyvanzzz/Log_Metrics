#!/usr/bin/env bash
# MVPruner / FastV quality benchmark on DriveLMM-o1 (one RTX 4090): generate every config (resumable), then offline ACC.
#
#   VENV_PATH=/path/venv CHECKPOINT_DIR=/path/ckpt CACHE_DIR=/path/partA_cache OUTPUT_DIR=/path/runs \
#   [CONFIGS="mvpruner_153 mvpruner_76 fastv_153 fastv_76"] [BASE_RUN=/path/o1l4/full] [DEVICE=cuda:0] [BATCH_SIZE=4] \
#   bash scripts/run_prune_4090.sh
#
# The venv needs requirements.txt (transformers==4.46.3). Re-running the script resumes every config where it stopped.
# Results: OUTPUT_DIR/<config>/{predictions.jsonl, stages.jsonl, run.json, resources.json, merge.json, acc.json}; logs in OUTPUT_DIR/logs.
# GPT score afterwards: python -m drivelmm_o1.judge --run-dir OUTPUT_DIR/<config> ...
set -euo pipefail

: "${VENV_PATH:?set VENV_PATH}"
: "${CHECKPOINT_DIR:?set CHECKPOINT_DIR}"
: "${CACHE_DIR:?set CACHE_DIR}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
CONFIGS="${CONFIGS:-mvpruner_153 mvpruner_76 fastv_153 fastv_76}"
BASE_RUN="${BASE_RUN:-}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-4}"

KNOWN=" mvpruner_153 mvpruner_76 fastv_153 fastv_76 "
for config in $CONFIGS; do
    if [[ "$KNOWN" != *" $config "* ]]; then
        echo "unknown config: $config (choose from:$KNOWN)" >&2
        exit 2
    fi
done

if [ -x "$VENV_PATH/bin/python" ]; then
    PY="$VENV_PATH/bin/python"
elif [ -x "$VENV_PATH/Scripts/python.exe" ]; then
    PY="$VENV_PATH/Scripts/python.exe"
else
    echo "no python in $VENV_PATH" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p "$OUTPUT_DIR/logs"
LOG="$OUTPUT_DIR/logs/run_prune_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "host: $(hostname)  start: $(date -Is)  repo: $REPO"
echo "configs: $CONFIGS  batch: $BATCH_SIZE  device: $DEVICE"
if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
    nvidia-smi
fi
"$PY" -c "import sys, torch, transformers; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
"$PY" -c "import sys, transformers; sys.exit(0 if transformers.__version__ == '4.46.3' else 'transformers==4.46.3 is required (requirements.txt)')"

for config in $CONFIGS; do
    echo "== generate $config  $(date -Is)"
    "$PY" -m drivelmm_o1_prune generate --config "$config" --checkpoint-dir "$CHECKPOINT_DIR" --cache-dir "$CACHE_DIR" \
        --out "$OUTPUT_DIR" --batch-size "$BATCH_SIZE" --device "$DEVICE"
done

for config in $CONFIGS; do
    echo "== acc $config"
    if [ -n "$BASE_RUN" ]; then
        "$PY" -m drivelmm_o1_prune acc --run-dir "$OUTPUT_DIR/$config" --base-run "$BASE_RUN"
    else
        "$PY" -m drivelmm_o1_prune acc --run-dir "$OUTPUT_DIR/$config"
    fi
done
echo "done: $(date -Is)"
