#!/usr/bin/env bash
# Latency of Prune2Drive with 109 tokens after layer 0 (153.6 per layer on average = 90% pruned) on DriveLMM-o1 8B, for `submit`.
# It runs submit_efficiency_p2d.sh of the branch, so the protocol is the one of the prune2drive_153 row; only the config and the
# result folder differ. base and MVPruner are not measured again.
# Usage on the login node (after the branch is pushed to GitHub):
#   curl -fL -o ~/run_p2d_109_lat.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/drivelmm-o1/scripts/rtx_4090/submit_efficiency_p2d_109.sh \
#     && chmod +x ~/run_p2d_109_lat.sh && submit ~/run_p2d_109_lat.sh --gpu-memory 22000
# The job stops with exit code 3, before any download, when the GPU is already in use: submit it again later.
set -euo pipefail

export CONFIGS="prune2drive_109"
export OUT_HOME="$HOME/my_drivelmmo1/outputs_eff_p2d_109"
export REPO_URL="${REPO_URL:-https://github.com/huyvanzzz/Log_Metrics.git}"
export REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MAX_IDLE_UTIL=10          # percent; an idle GPU of this server reads 0, a shared one read 99

echo "=== 0. Check that nobody else is using the GPU ==="
for _ in 1 2 3 4 5; do
    # HAMi mixes its own log lines into the output, so only a line that is a plain number counts.
    util="$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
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

CODE="$(mktemp -d /tmp/uet_p2d109_XXXXXX)"
trap 'rm -rf "$CODE"' EXIT
git clone -q --depth 1 -b "$REPO_BRANCH" "$REPO_URL" "$CODE/repo"
if ! grep -q "AVERAGE_CONFIGS" "$CODE/repo/drivelmm_o1_select/efficiency.py"; then
    echo "STOP: branch $REPO_BRANCH cannot measure prune2drive_109 yet (was it pushed?)" >&2
    exit 2
fi
bash "$CODE/repo/scripts/rtx_4090/submit_efficiency_p2d.sh"
