#!/usr/bin/env bash
# How far is the Part B run on the Colab runtime? Read-only: starts and stops nothing.
#
#   wsl -d Ubuntu -- bash /mnt/d/AD/Visualize-DriveLMMo1/scripts/colab_progress.sh [SESSION] [RUN]
#
# SESSION defaults to the one `colab sessions` lists first, RUN to `full` (or `smoke_cache`, `calibration`). TOTAL=n overrides the sample count.
export PATH="$HOME/.local/bin:$PATH"
SESSION="${1:-}"
RUN="${2:-full}"
TOTAL="${TOTAL:-4634}"
[ -n "$SESSION" ] || SESSION="$(colab sessions 2>/dev/null | grep -oE '\bo1[A-Za-z0-9_-]*' | head -n1)"
[ -n "$SESSION" ] || { echo 'no active Colab session (colab sessions is empty)'; exit 1; }
cell="$(cat <<REMOTE
%%bash
f=/content/runs/$RUN/predictions.jsonl
done_n=0; [ -f "\$f" ] && done_n=\$(wc -l < "\$f")
log=/content/logs/$RUN.log
start=\$(stat -c %W "\$log" 2>/dev/null || echo 0); [ "\$start" -gt 0 ] || start=\$(stat -c %Y "\$log" 2>/dev/null || echo 0)
now=\$(date +%s); el=\$((now - start))
echo "run $RUN: \$done_n / $TOTAL samples"
if [ "\$done_n" -gt 0 ] && [ "\$start" -gt 0 ]; then
  python3 -c "d=\$done_n;t=$TOTAL;e=\$el;r=e/d;print(f'  {100*d/t:.1f}% | elapsed {e/60:.0f} min | {r:.1f} s/sample incl. model load | ETA about {(t-d)*r/60:.0f} min')"
fi
if [ -f /content/logs/$RUN.exit ]; then echo "  job finished, exit code \$(cat /content/logs/$RUN.exit)"; else pgrep -f 'drivelmm_o1.cli' >/dev/null && echo '  job is running' || echo '  no job running'; fi
echo '  log:'; tail -n 2 "\$log" 2>/dev/null | cut -c1-160 | sed 's/^/    /'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  gpu: /'
REMOTE
)"
printf '%s\n' "$cell" | timeout 120 colab exec -s "$SESSION" 2>&1 | grep -vE 'new version of Colab|colab update|enable_update_check|^\s*$'
colab usage 2>&1 | grep -E 'balance|rate'
