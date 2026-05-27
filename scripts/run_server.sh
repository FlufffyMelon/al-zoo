#!/bin/bash
# run_server.sh: Start Redis server with persistence configuration

set -euo pipefail

REDIS_HOST="0.0.0.0" REDIS_PORT=6379 DB_DIR="/home/jovyan/tsypin/redis_db"

while [[ $# -gt 0 ]]; do
  case $1 in
    --redis-host) REDIS_HOST="$2"; shift 2 ;;
    --redis-port) REDIS_PORT="$2"; shift 2 ;;
    --db-dir)     DB_DIR="$2"; shift 2 ;;
    *) echo "Usage: $0 [--redis-host HOST] [--redis-port PORT] [--db-dir DIR]"; exit 1 ;;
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

trap 'echo "Shutting down Redis..."; redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" shutdown; exit 0' INT TERM

echo "Server running. Press Ctrl+C to shut down."
while true; do sleep 3600; done
