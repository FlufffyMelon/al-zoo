#!/bin/bash
# run_server.sh: Start Redis server + reaper daemon
#
# The reaper requeues DFT tasks abandoned by dead workers.
# It starts automatically alongside Redis and is killed on shutdown.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"

REDIS_HOST="0.0.0.0" REDIS_PORT=6379 DB_DIR="/home/jovyan/tsypin/redis_db"
REAPER_INTERVAL=15

while [[ $# -gt 0 ]]; do
  case $1 in
    --redis-host) REDIS_HOST="$2"; shift 2 ;;
    --redis-port) REDIS_PORT="$2"; shift 2 ;;
    --db-dir)     DB_DIR="$2"; shift 2 ;;
    --reaper-interval) REAPER_INTERVAL="$2"; shift 2 ;;
    *) echo "Usage: $0 [--redis-host HOST] [--redis-port PORT] [--db-dir DIR] [--reaper-interval SEC]"; exit 1 ;;
  esac
done

mkdir -p "$DB_DIR"

if redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" ping 2>/dev/null; then
  echo "Redis already running at $REDIS_HOST:$REDIS_PORT"
else
  REDIS_CONF="./redis_$REDIS_PORT.conf"
  echo "Starting Redis at $REDIS_HOST:$REDIS_PORT..."

  cat > "$REDIS_CONF" <<EOF
bind $REDIS_HOST
port $REDIS_PORT
daemonize yes
pidfile ./redis_$REDIS_PORT.pid
dbfilename dump_$REDIS_PORT.rdb
dir $DB_DIR
loglevel verbose
save 900 1
save 300 10
save 60 10000
stop-writes-on-bgsave-error yes
rdbcompression yes
rdbchecksum yes
EOF

  redis-server "$REDIS_CONF"
  sleep 2

  redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" ping >/dev/null || { echo "ERROR: Redis failed to start"; exit 1; }
  echo "Redis started successfully"
fi

# Start the reaper alongside Redis
REAPER_SCRIPT="$BASE_DIR/distributed_dft/reaper.py"
REAPER_PID=""
if [[ -f "$REAPER_SCRIPT" ]]; then
  echo "Starting reaper (interval=${REAPER_INTERVAL}s)..."
  python "$REAPER_SCRIPT" \
    --redis-host localhost --redis-port "$REDIS_PORT" \
    --interval "$REAPER_INTERVAL" &
  REAPER_PID=$!
  echo "Reaper started (pid $REAPER_PID)"
else
  echo "WARNING: reaper script not found at $REAPER_SCRIPT"
fi

trap '
  echo "Shutting down..."
  [ -n "$REAPER_PID" ] && kill "$REAPER_PID" 2>/dev/null
  redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" shutdown
  exit 0
' INT TERM

echo "Redis + reaper running. Press Ctrl+C to shut down."
wait
