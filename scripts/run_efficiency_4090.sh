#!/usr/bin/env bash
# Single-GPU efficiency benchmark (RTX 4090): base, MVPruner and FastV on the shared 2,000-question sample.
#   submit scripts/run_efficiency_4090.sh --gpu-memory 20000
# Required: PROJECTED_CACHE_DIR PREPARED_FILE OUTPUT_DIR, and SAMPLE_IDS the first time (OUTPUT_DIR keeps an
# immutable copy as efficiency_sample_ids.json), plus the model as EITHER MERGED_MODEL_DIR (an existing merged
# folder) OR ADAPTER_REPO + ADAPTER_REVISION (the merged model is then built from the LoRA adapter).
# Optional: VENV_PATH INPUTS_JSONL CONFIGS (any registered method name, default the five baselines).
set -euo pipefail

VENV_PATH="${VENV_PATH:-}"
MERGED_MODEL_DIR="${MERGED_MODEL_DIR:-}"
ADAPTER_REPO="${ADAPTER_REPO:-}"
ADAPTER_REVISION="${ADAPTER_REVISION:-}"
PROJECTED_CACHE_DIR="${PROJECTED_CACHE_DIR:?set PROJECTED_CACHE_DIR}"
PREPARED_FILE="${PREPARED_FILE:?set PREPARED_FILE}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
INPUTS_JSONL="${INPUTS_JSONL:-}"
SAMPLE_IDS="${SAMPLE_IDS:-}"
CONFIGS="${CONFIGS:-base mvpruner_153 mvpruner_76 fastv_153 fastv_76}"

if [[ -z "$MERGED_MODEL_DIR" && ( -z "$ADAPTER_REPO" || -z "$ADAPTER_REVISION" ) ]]; then
    echo "Set MERGED_MODEL_DIR, or both ADAPTER_REPO and ADAPTER_REVISION." >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "$VENV_PATH" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_PATH/bin/activate"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR"
{
    echo "host:      $(hostname)"
    echo "time:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs:   $CONFIGS"
    echo "--- nvidia-smi ---"
    nvidia-smi || echo "nvidia-smi unavailable"
    echo "--- versions ---"
    python --version
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0))"
} 2>&1 | tee "$OUTPUT_DIR/run_info.txt"

args=(--output-dir "$OUTPUT_DIR" --projected-cache-dir "$PROJECTED_CACHE_DIR"
      --prepared-file "$PREPARED_FILE" --resume --configs $CONFIGS)
[[ -n "$MERGED_MODEL_DIR" ]] && args+=(--merged-model-dir "$MERGED_MODEL_DIR")
[[ -n "$ADAPTER_REPO" ]] && args+=(--adapter-repo "$ADAPTER_REPO" --adapter-revision "$ADAPTER_REVISION")
[[ -n "$INPUTS_JSONL" ]] && args+=(--inputs-jsonl "$INPUTS_JSONL")
[[ -n "$SAMPLE_IDS" ]] && args+=(--sample-ids "$SAMPLE_IDS")

python -m internvl_efficiency "${args[@]}"
