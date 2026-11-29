#!/usr/bin/env bash
# Run the DFT-LBFGS driver on the redis-server head node (next to Redis), detached.
#
#   scripts/dft_lbfgs/run_dft_lbfgs.sh start  <name> [driver args...]   # e.g. --max-iter 200
#   scripts/dft_lbfgs/run_dft_lbfgs.sh stop   <name>
#   scripts/dft_lbfgs/run_dft_lbfgs.sh status <name>
#
# Output: results/dft_lbfgs/<name>/. `start` on an existing run resumes it (the
# driver replays its logs); passing a larger --max-iter extends finished runs.
# The driver is wrapped in a restart loop: a crash (or Redis being down at
# startup) restarts it after 60 s; a clean finish or `stop` ends the loop.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-python}"
ACTION="${1:?start|stop|status}"; NAME="${2:?run name}"; shift 2
OUT="$REPO/results/dft_lbfgs/$NAME"
PIDFILE="$OUT/supervisor.pid"

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "$ACTION" in
start)
    if running; then echo "already running (supervisor pid $(cat "$PIDFILE"))"; exit 1; fi
    mkdir -p "$OUT"
    rm -f "$OUT/STOP"
    cd "$REPO"
    nohup setsid bash -c '
        OUT="$1"; PY="$2"; shift 2
        while true; do
            "$PY" scripts/dft_lbfgs/dft_lbfgs_optimize.py run --out-dir "$OUT" "$@" && break
            rc=$?
            [[ -f "$OUT/STOP" ]] && break
            echo "[$(date "+%F %T")] driver exited rc=$rc; restarting in 60 s"
            sleep 60
            [[ -f "$OUT/STOP" ]] && break
        done' _ "$OUT" "$PY" "$@" >> "$OUT/stdout.log" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    sleep 5
    echo "started supervisor pid $(cat "$PIDFILE"); log: $OUT/driver.log"
    tail -3 "$OUT/driver.log" 2>/dev/null || true
    ;;
stop)
    touch "$OUT/STOP"
    # SIGTERM lets the driver finish its pass; pending tasks are picked up on resume.
    pkill -TERM -f "[d]ft_lbfgs_optimize.py run --out-dir $OUT( |$)" || true
    for _ in $(seq 30); do running || break; sleep 1; done
    running && echo "supervisor still alive (pid $(cat "$PIDFILE"))" || echo "stopped"
    ;;
status)
    running && echo "RUNNING (supervisor pid $(cat "$PIDFILE"))" || echo "NOT RUNNING"
    [[ -f "$OUT/status.json" ]] && head -12 "$OUT/status.json"
    tail -3 "$OUT/driver.log" 2>/dev/null || true
    ;;
*) echo "unknown action $ACTION"; exit 1 ;;
esac
