#!/usr/bin/env bash
# Part B from the local machine: drives a Colab runtime with the `colab` CLI (google-colab-cli, Linux/macOS only -> run it inside WSL).
#
#   wsl -d Ubuntu -- bash /mnt/d/AD/Visualize-DriveLMMo1/scripts/colab_partB.sh <step>
#
# Steps, in the order you normally run them (the runtime keeps running between steps and BURNS COMPUTE UNITS until `stop`):
#   up         allocate the runtime                      (GPU=A100|G4|L4|T4|H100|none, default A100; none = CPU only)
#   setup      upload this folder, install the pins, Java, scoring preflight
#   selftest   run the CPU test suite on the runtime (works on a CPU-only runtime too: GPU=none)
#   model      download the 16.2 GB checkpoint on the runtime (Hugging Face)
#   cache      download + verify the Part A cache from Kaggle (kagglehub)
#   images     upload + unzip the DriveLM val images (only needed for image mode)
#   calibrate  try batch 1,2,4,.. in cache mode and print the table (A100 / G4; L4 stays at BATCH=1)
#   smoke      150 samples (SMOKE_PER_TYPE=15): image mode (if IMAGES=1), cache mode, scores, no-marker report, comparison
#   full       all 4634 samples, resumable (MODE=cache|image, BATCH=n)
#   status     tail of every log + compute-unit balance
#   drive      mount Google Drive on the runtime (YOU must click the consent link and press Enter in this terminal within ~2 minutes)
#   backup     start the loop that copies the run to Drive every 15 minutes (scripts/vm_backup.py; needs `drive` first)
#   restore    after a NEW runtime replaced a lost one (up, setup, model, cache, drive done): rebuild /content/runs/full from the Drive
#              backup (scripts/restore_run.py); then `calibrate` if the GPU changed and `full` (BATCH=n) carries on where it stopped
#   pull       download the results to OUT_LOCAL
#   check      sessions + compute-unit balance
#   stop       release the runtime
#
# Long steps run in the background on the runtime (nohup) and are polled, so a dropped connection loses nothing: run the same step
# again to keep waiting (`full` resumes from the last finished sample). DRY_RUN=1 prints every command instead of running it.
set -Eeuo pipefail
export PATH="$HOME/.local/bin:$PATH"          # `uv tool install` puts `colab` here; a non-login shell does not have it on PATH

COLAB="${COLAB:-colab}"
SESSION="${SESSION:-o1}"
GPU="${GPU:-A100}"
BATCH="${BATCH:-1}"
MODE="${MODE:-cache}"
IMAGES="${IMAGES:-0}"
SMOKE_PER_TYPE="${SMOKE_PER_TYPE:-15}"
DRY_RUN="${DRY_RUN:-0}"
POLL_SECONDS="${POLL_SECONDS:-30}"
REMOTE_TIMEOUT="${REMOTE_TIMEOUT:-300}"       # seconds a single remote call may take (long work runs as a background job)
KAGGLE_DATASET="${KAGGLE_DATASET:-huyhuy12334/cache-drivelmmo1-test}"
CACHE_SHA256="${CACHE_SHA256:-e62efe112df07c39bdc32a10f53a801d23ed3eaa7d880a786e5b0b2f7048de3c}"
IMAGES_ZIP="${IMAGES_ZIP:-/mnt/d/Downloads/drivelm_nus_imgs_val.zip}"
OUT_LOCAL="${OUT_LOCAL:-/mnt/d/Downloads/drivelmm_o1_runs/$SESSION}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE=/content/code
CKPT=/content/ckpt
RUNS=/content/runs
LOGS=/content/logs
IMG=/content/images
CACHE_FILE=/content/cache_path.txt
DRIVE_BACKUP="${DRIVE_BACKUP:-/content/drive/MyDrive/drivelmm_o1_runs/full}"
RUN_FILES="predictions.jsonl scores.json resources.json merge.json run.json samples.json calibration.json attn_last.npy attn_mean.npy"

say() { printf '\n== %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

on_error() {
  printf '\n!! step failed. The runtime "%s" may still be running and burning compute units: run `check`, then `stop` when done.\n' "$SESSION" >&2
}
trap on_error ERR

# run a local command (or show it)
local_run() {
  if [ "$DRY_RUN" = 1 ]; then printf '+ %s\n' "$*" >&2; else "$@"; fi
}

# run a bash script (from stdin) on the runtime, through `colab exec` as an IPython %%bash cell.
# (`colab ssh` hung for minutes before running anything on a fresh runtime, so it is not used.) `colab exec` always exits 0, even when the
# cell fails, so the script's own exit code is printed as a marker line and read back here; no marker = exec failed or timed out.
remote() {
  local script out rc
  script="$(cat)"
  if [ "$DRY_RUN" = 1 ]; then
    printf '[remote %s]\n%s\n' "$SESSION" "$script" >&2
    return 0
  fi
  out="$(printf '%%%%bash\n( set -euo pipefail\n%s\n)\necho "__REMOTE_RC=$?"\n' "$script" | timeout "$REMOTE_TIMEOUT" "$COLAB" exec -s "$SESSION" 2>&1)" || true
  printf '%s\n' "$out" | grep -v -e '^__REMOTE_RC=' -e 'A new version of Colab CLI' -e "colab update" -e enable_update_check | grep -v '^\s*$' || true
  rc="$(printf '%s\n' "$out" | sed -n 's/^__REMOTE_RC=//p' | tail -n 1)"
  [ -n "$rc" ] || { printf 'error: no exit marker from the runtime (colab exec failed or timed out after %ss)\n' "$REMOTE_TIMEOUT" >&2; return 1; }
  return "$rc"
}

# start a background job on the runtime: log in $LOGS/<name>.log, exit code in $LOGS/<name>.exit
job_start() {
  local name="$1" cmd="$2"
  remote <<EOF
mkdir -p $LOGS $RUNS
rm -f $LOGS/$name.exit
setsid nohup bash -c 'cd $CODE; ( set -e; $cmd ); echo \$? > $LOGS/$name.exit' > $LOGS/$name.log 2>&1 < /dev/null &
echo "started $name"
EOF
}

# poll a background job; prints the log tail while it runs and the last 60 lines when it ends; non-zero exit if the job failed
job_wait() {
  local name="$1" status code failures=0
  if [ "$DRY_RUN" = 1 ]; then printf '+ wait for job %s (poll %ss)\n' "$name" "$POLL_SECONDS" >&2; return 0; fi
  while :; do
    if status="$(remote <<EOF
if [ -f $LOGS/$name.exit ]; then echo "EXIT=\$(cat $LOGS/$name.exit)"; else echo "EXIT="; fi
tail -n 3 $LOGS/$name.log 2>/dev/null | cut -c1-200 || true
EOF
)"; then
      failures=0
    else
      failures=$((failures + 1)); status=""
      printf '[%s] could not reach the runtime (%s/10)\n' "$name" "$failures" >&2
      [ "$failures" -lt 10 ] || die "runtime unreachable; the job keeps running there: run the step again or \`status\`"
    fi
    code="$(printf '%s\n' "$status" | sed -n 's/^EXIT=//p' | head -n1)"
    if [ -n "$code" ]; then
      say "job $name ended with exit code $code (last lines of its log)"
      remote <<EOF
tail -n 60 $LOGS/$name.log | cut -c1-240
EOF
      [ "$code" = 0 ] || return 1
      return 0
    fi
    printf '[%s] %s\n' "$name" "$(printf '%s\n' "$status" | tail -n 1)" >&2
    sleep "$POLL_SECONDS"
  done
}

job() { job_start "$1" "$2"; job_wait "$1"; }

cache_path() { echo '$(cat '"$CACHE_FILE"')'; }

step_up() {
  # `colab new --gpu <unknown value>` silently falls back to an A100, so only known names are passed through
  local gpu_args=()
  case "$GPU" in
    T4|L4|G4|A100|H100) gpu_args=(--gpu "$GPU") ;;
    none|cpu|CPU) ;;
    *) die "GPU must be one of T4 L4 G4 A100 H100 none (got '$GPU')" ;;
  esac
  say "allocate ${gpu_args[*]:-a CPU-only runtime} as session $SESSION"
  local_run "$COLAB" new -s "$SESSION" "${gpu_args[@]}"
  local_run "$COLAB" status -s "$SESSION"
  say "the runtime is billing now: run \`stop\` when you are done"
}

step_setup() {
  say "pack and upload the code, install the pins"
  local tar_file
  tar_file="$(mktemp -d)/o1_code.tgz"
  local_run tar -czf "$tar_file" -C "$ROOT" --exclude='.venv*' --exclude=.cache --exclude=.git --exclude=__pycache__ \
    --exclude=.pytest_cache --exclude=notebooks --exclude=constraints.txt .
  local_run "$COLAB" upload -s "$SESSION" "$tar_file" /content/o1_code.tgz
  remote <<EOF
rm -rf $CODE && mkdir -p $CODE && tar -xzf /content/o1_code.tgz -C $CODE
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || echo "no GPU on this runtime"
python3 -c "import sys, torch; print('python3 =', sys.version.split()[0], '| torch', torch.__version__)"
EOF
  job setup "python3 scripts/remote_setup.py"
}

step_selftest() {
  say "run the CPU test suite on the runtime (tiny random checkpoint; checks Python / torch / transformers / peft / Java as they really are there)"
  job selftest "python3 -m pip install -q -r requirements-dev.txt -c constraints.txt && python3 -m pytest -q -p no:cacheprovider tests"
}

step_model() {
  say "download the checkpoint (16.2 GB) on the runtime"
  job model "python3 -m drivelmm_o1.cli download --checkpoint-dir $CKPT --what full --resources-dir $RUNS/shared"
}

step_cache() {
  say "download + verify the Part A cache ($KAGGLE_DATASET)"
  job cache "python3 -m drivelmm_o1.cli fetch-cache --dataset $KAGGLE_DATASET --sha256 $CACHE_SHA256 --write-path $CACHE_FILE"
}

step_images() {
  say "upload + unzip the DriveLM val images"
  [ "$DRY_RUN" = 1 ] || [ -f "$IMAGES_ZIP" ] || die "images zip not found: $IMAGES_ZIP (set IMAGES_ZIP=...)"
  local_run "$COLAB" upload -s "$SESSION" "$IMAGES_ZIP" /content/images.zip
  remote <<EOF
mkdir -p $IMG && unzip -q -o /content/images.zip -d $IMG && rm -f /content/images.zip
echo "images: \$(find $IMG -name '*.jpg' | wc -l) jpg files"
EOF
}

step_calibrate() {
  say "calibrate the batch size (cache mode, longest prompts, 700 new tokens)"
  job calibrate "python3 -m drivelmm_o1.cli calibrate --checkpoint-dir $CKPT --cache-dir $(cache_path) --out $RUNS/calibration --smoke-per-type $SMOKE_PER_TYPE --new-tokens 700"
}

step_smoke() {
  say "smoke run: $((SMOKE_PER_TYPE * 10)) samples, batch $BATCH"
  local cmd=""
  if [ "$IMAGES" = 1 ]; then
    cmd+="python3 -m drivelmm_o1.cli generate --checkpoint-dir $CKPT --image-root $IMG --out $RUNS/smoke_image --batch-size $BATCH --smoke-per-type $SMOKE_PER_TYPE"
    cmd+=" && python3 -m drivelmm_o1.cli score --run-dir $RUNS/smoke_image && python3 -m drivelmm_o1.cli report --run-dir $RUNS/smoke_image && "
  fi
  cmd+="python3 -m drivelmm_o1.cli generate --checkpoint-dir $CKPT --cache-dir $(cache_path) --out $RUNS/smoke_cache --batch-size $BATCH --smoke-per-type $SMOKE_PER_TYPE"
  cmd+=" && python3 -m drivelmm_o1.cli score --run-dir $RUNS/smoke_cache"
  if [ "$IMAGES" = 1 ]; then
    cmd+=" && python3 -m drivelmm_o1.cli report --run-dir $RUNS/smoke_cache --compare-with $RUNS/smoke_image"
  else
    cmd+=" && python3 -m drivelmm_o1.cli report --run-dir $RUNS/smoke_cache"
  fi
  job smoke "$cmd"
}

step_full() {
  say "full run ($MODE mode, batch $BATCH); run this step again after a disconnect to keep waiting"
  local source
  if [ "$MODE" = cache ]; then source="--cache-dir $(cache_path)"; else source="--image-root $IMG"; fi
  # a restart of the job resumes from predictions.jsonl; waiting again on a still-running job needs no new start
  if [ "$DRY_RUN" != 1 ] && [ "$(remote <<EOF
if [ -f $LOGS/full.exit ] || ! pgrep -f 'drivelmm_o1.cli generate' >/dev/null; then echo idle; else echo running; fi
EOF
)" = running ]; then
    say "a full run is already running: only waiting"
    job_wait full
    return
  fi
  job full "python3 -m drivelmm_o1.cli generate --checkpoint-dir $CKPT $source --out $RUNS/full --batch-size $BATCH && python3 -m drivelmm_o1.cli score --run-dir $RUNS/full && python3 -m drivelmm_o1.cli resources --dir $RUNS/full"
}

step_drive() {
  say "mount Google Drive on $SESSION: open the link it prints, allow access, then press Enter HERE within about 2 minutes (a late Enter = 'mount failed': run it again)"
  if [ "$DRY_RUN" != 1 ]; then
    local mounted
    mounted="$(remote <<EOF || true
test -d /content/drive/MyDrive && echo mounted
EOF
)"
    if [ "$mounted" = mounted ]; then say "Drive is already mounted"; return 0; fi
  fi
  local_run "$COLAB" drivemount -s "$SESSION"
  remote <<EOF
test -d /content/drive/MyDrive && echo "Drive mounted at /content/drive"
EOF
}

step_backup() {
  say "start the Drive backup loop on $SESSION (every ${BACKUP_MINUTES:-15} min, run ${BACKUP_RUN:-full})"
  remote <<EOF
test -d /content/drive/MyDrive || { echo "Google Drive is not mounted on this runtime: run the drive step first"; exit 1; }
if pgrep -f '[v]m_backup.py' >/dev/null; then
  echo "the backup loop is already running"
else
  cd $CODE && setsid nohup python3 scripts/vm_backup.py ${BACKUP_RUN:-full} ${BACKUP_MINUTES:-15} >> $LOGS/backup.log 2>&1 < /dev/null &
  sleep 15
  tail -n 3 $LOGS/backup.log
fi
EOF
}

step_restore() {
  say "rebuild $RUNS/full from the Drive backup $DRIVE_BACKUP"
  remote <<EOF
test -f $DRIVE_BACKUP/run.json || { echo "no backup at $DRIVE_BACKUP: is Drive mounted (step drive)?"; exit 1; }
test ! -e $RUNS/full/predictions.jsonl || { echo "$RUNS/full already holds a run: nothing restored"; exit 1; }
EOF
  job restore "python3 scripts/restore_run.py --drive $DRIVE_BACKUP --out $RUNS/full"
  say "next: calibrate if the GPU is not the old one, then full (BATCH=n): it resumes with the rows that were restored"
}

step_status() {
  remote <<EOF
for f in $LOGS/*.log; do [ -e "\$f" ] || continue; echo "--- \$f"; tail -n 4 "\$f" | cut -c1-200; done
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h /content | tail -n 1
EOF
  local_run "$COLAB" usage
}

step_pull() {
  say "download results to $OUT_LOCAL"
  local run name present
  for run in calibration smoke_image smoke_cache full; do
    if [ "$DRY_RUN" = 1 ]; then present="$RUN_FILES"; else
      present="$(remote <<EOF
cd $RUNS/$run 2>/dev/null && ls -1 | tr '\n' ' ' || true
echo
EOF
)"
    fi
    [ -n "${present// /}" ] || continue
    mkdir -p "$OUT_LOCAL/$run"
    for name in $RUN_FILES; do
      case " $present " in *" $name "*) local_run "$COLAB" download -s "$SESSION" "$RUNS/$run/$name" "$OUT_LOCAL/$run/$name";; esac
    done
  done
  say "done: $OUT_LOCAL"
}

step_check() {
  local_run "$COLAB" sessions
  local_run "$COLAB" usage
}

step_stop() {
  # releasing the runtime deletes everything on it (model, cache, results): only on purpose (FORCE_STOP=1)
  if [ "${FORCE_STOP:-0}" != 1 ]; then
    say "stop is disabled on purpose (the runtime $SESSION keeps running and burns compute units): FORCE_STOP=1 to really release it"
    step_check
    return 0
  fi
  say "release the runtime $SESSION"
  local_run "$COLAB" stop -s "$SESSION"
  step_check
}

case "${1:-}" in
  up|setup|selftest|model|cache|images|calibrate|smoke|full|status|drive|backup|restore|pull|check|stop) "step_$1" ;;
  *) awk 'NR > 1 && /^set -/ { exit } NR > 1' "${BASH_SOURCE[0]}"; [ -z "${1:-}" ] || die "unknown step: $1" ;;
esac
