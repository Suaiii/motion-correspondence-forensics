#!/usr/bin/env bash
# Run as part of an already authorized cloud job. Keep original launcher logs intact.
set -euo pipefail
cd "${1:?server project root}"
run=runs/r016_overnight_20261213_v1
exec 8>"$run/watchdog.lock"
flock -n 8
[[ -f "$run/launch.lock" && -x "$run/launch.sh" ]]
log() { printf '%s %s\n' "$(date -Is)" "$*"; }
# Wait outside the GPU lock; this watcher never interrupts a running launcher.
flock "$run/launch.lock" true
for attempt in 1 2; do
  status=missing
  [[ ! -f "$run/launcher.exit" ]] || status=$(awk '{ print $NF }' "$run/launcher.exit")
  if [[ "$status" == 0 ]]; then log 'queue exited successfully'; exit 0; fi
  if [[ "$status" != missing && "$status" != 137 && "$status" != 143 ]] &&
      ! tail -n 30 "$run/launcher.log" | grep -Ei '(^|: )(OSError: \[Errno (4|11|110|116)\]|BlockingIOError: \[Errno 11\])|CUDA out of memory' >/dev/null; then
    if ! grep -q '"exit_code": 1' "$run/queue_failures.json" 2>/dev/null; then
      log "manual diagnosis required after launcher exit $status"
      exit 1
    fi
    if [[ ! -s "$run/queue_result.json" ]]; then
      log 'existing task failures plus a distinct launcher problem; no automatic restart'; exit 1
    fi
  fi
  [[ ! -f "$run/launcher.exit" ]] || cp -p "$run/launcher.exit" "$run/launcher.exit.attempt$attempt"
  [[ ! -f "$run/queue_failures.json" ]] || cp -p "$run/queue_failures.json" "$run/queue_failures.attempt$attempt.json"
  [[ ! -f "$run/queue_result.json" ]] || cp -p "$run/queue_result.json" "$run/queue_result.attempt$attempt.json"
  flock runs/r016_training_20261201/gpu.lock true
  log "bounded recovery attempt $attempt from launcher status $status"
  "$run/launch.sh" </dev/null >> "$run/launcher.log" 2>&1 || true
  if [[ -f "$run/launcher.exit" ]] && [[ $(awk '{ print $NF }' "$run/launcher.exit") == 0 ]]; then
    log 'queue exited successfully after recovery'; exit 0
  fi
done
log 'recovery attempts exhausted; inspect launcher and failure receipts'; exit 1
