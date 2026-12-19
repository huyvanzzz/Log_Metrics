#!/usr/bin/env bash
# One self-updating line with the progress of a run on the Colab runtime (like tqdm). Read-only: starts and stops nothing. Ctrl-C to leave.
#
#   wsl -d Ubuntu -- bash /mnt/d/AD/Visualize-DriveLMMo1/scripts/colab_watch.sh [SESSION] [RUN] [SECONDS_BETWEEN_UPDATES]
#   defaults: the first session of `colab sessions`, run `full`, 120 s.   TOTAL=n overrides the sample count (4634).
export PATH="$HOME/.local/bin:$PATH"
SESSION="${1:-}"; RUN="${2:-full}"; EVERY="${3:-120}"; TOTAL="${TOTAL:-4634}"
[ -n "$SESSION" ] || SESSION="$(colab sessions 2>/dev/null | grep -oE '\bo1[A-Za-z0-9_-]*' | head -n1)"
[ -n "$SESSION" ] || { echo 'no active Colab session'; exit 1; }
cell="%%bash
f=/content/runs/$RUN/predictions.jsonl
n=0; [ -f \$f ] && n=\$(wc -l < \$f)
ex=none; [ -f /content/logs/$RUN.exit ] && ex=\$(cat /content/logs/$RUN.exit)
g=\$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ' ')
echo \"WATCH \$n \$(date +%s) \$ex \$g\""
t0=""; n0=""; hist=()
fmt() { local s=$1; printf '%dh%02dm' $((s / 3600)) $(((s % 3600) / 60)); }
while :; do
  out="$(printf '%s\n' "$cell" | timeout 90 colab exec -s "$SESSION" 2>&1 | grep '^WATCH ' | tail -n1)"
  if [ -z "$out" ]; then printf '\r%s  runtime did not answer, retrying...\033[K' "$RUN"; sleep "$EVERY"; continue; fi
  read -r _ n now ex util mem <<<"$out"
  [ -n "$t0" ] || { t0=$now; n0=$n; }
  hist+=("$now:$n"); [ ${#hist[@]} -gt 6 ] && hist=("${hist[@]:1}")       # rate over the last ~10 minutes
  first="${hist[0]}"; dt=$((now - ${first%%:*})); dn=$((n - ${first##*:}))
  if [ "$dn" -gt 0 ] && [ "$dt" -gt 0 ]; then
    sps=$(awk "BEGIN{printf \"%.1f\", $dt/$dn}"); eta=$(( (TOTAL - n) * dt / dn )); extra="$sps s/sample | ETA $(fmt $eta)"
  else extra="measuring speed..."; fi
  pct=$(awk "BEGIN{printf \"%.1f\", 100*$n/$TOTAL}")
  printf '\r%s %s/%s (%s%%) | %s | GPU %s%% %s MiB | %s\033[K' "$RUN" "$n" "$TOTAL" "$pct" "$extra" "${util:-?}" "${mem:-?}" "$(date +%H:%M)"
  if [ "$ex" != none ]; then printf '\n%s finished with exit code %s\n' "$RUN" "$ex"; break; fi
  [ "${ONCE:-0}" = 1 ] && { printf '\n'; break; }
  sleep "$EVERY"
done
