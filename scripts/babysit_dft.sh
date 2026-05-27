#!/bin/bash
# babysit_dft.sh: Launches DFT calculation clients via SSH tunnel to central server

set -Eeuo pipefail

if [ "$#" -lt 4 ]; then
    cat <<EOF
Usage: $0 <redis_host> <redis_port> <local_redis_port> <num_clients> [threads=4] [timeout=600] [verbose=false] [log_dir=logs] [client_dir]
Example: $0 sr003 6379 6380 8 8 600 false ../logs /tmp/custom_client_dir
EOF
    exit 1
fi

REMOTE_HOST=$1 REDIS_PORT=$2 LOCAL_REDIS_PORT=$3 NUM_CLIENTS=$4
THREADS_PER_CLIENT=${5:-4} TIMEOUT=${6:-600} VERBOSE=${7:-false} LOG_DIR=${8:-logs} CLIENT_DIR=${9:-}
TUNNEL_CREATED=false

# Per-instance Psi4 scratch directory in shared memory
PSI4_SCRATCH_DIR="/dev/shm/babysit_dft_$$"
export PSI4_SCRATCH_DIR

# Check if local port is already in use
if ss -ltnH "sport = :$LOCAL_REDIS_PORT" 2>/dev/null | grep -q .; then
    echo "Error: Port $LOCAL_REDIS_PORT already in use. Choose another local port."
    exit 1
fi

# Establish SSH tunnel
echo "Setting up SSH tunnel to $REMOTE_HOST:$REDIS_PORT via local port $LOCAL_REDIS_PORT..."
ssh -f -N -L "$LOCAL_REDIS_PORT:localhost:$REDIS_PORT" "$REMOTE_HOST"
TUNNEL_CREATED=true
echo "SSH tunnel established"

TOTAL_THREADS=$((NUM_CLIENTS * THREADS_PER_CLIENT))
AVAILABLE_THREADS=$(nproc)

echo "Starting $NUM_CLIENTS clients × $THREADS_PER_CLIENT threads = $TOTAL_THREADS total (available: $AVAILABLE_THREADS)"
[ -n "$CLIENT_DIR" ] && echo "Client directory: $CLIENT_DIR"
[ $TOTAL_THREADS -gt $AVAILABLE_THREADS ] && echo "WARNING: Using more threads than available CPUs"

cleanup() {
    echo "Stopping clients..."
    pkill -P "$$" 2>/dev/null || true
    # Remove only this instance's Psi4 scratch directory
    rm -rf "$PSI4_SCRATCH_DIR" 2>/dev/null || true
    $TUNNEL_CREATED && pkill -f "ssh -f -N -L $LOCAL_REDIS_PORT:localhost:$REDIS_PORT $REMOTE_HOST" 2>/dev/null || true
}
trap cleanup EXIT

# Clean leftover temp files and directories for this instance
rm -rf "$PSI4_SCRATCH_DIR" 2>/dev/null || true
rm -rf "$LOG_DIR"
[ -n "$CLIENT_DIR" ] && rm -rf "$CLIENT_DIR"

# Ensure scratch directory exists
mkdir -p "$PSI4_SCRATCH_DIR"

# Locate client script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
CLIENT_SCRIPT="$BASE_DIR/distributed_dft/dft_client.py"

# Start clients
for ((i=1; i<=NUM_CLIENTS; i++)); do
    echo "Starting client $i/$NUM_CLIENTS..."
    PYTHONPATH=$BASE_DIR python "$CLIENT_SCRIPT" \
        --redis-host localhost --redis-port "$LOCAL_REDIS_PORT" \
        --num-threads "$THREADS_PER_CLIENT" --timeout "$TIMEOUT" \
        --verbose "$VERBOSE" --log-dir "$LOG_DIR" --client-id "$i" \
        ${CLIENT_DIR:+--client-dir "$CLIENT_DIR"} &
    sleep 1
done

echo "All clients started. Press Ctrl+C to stop."
wait
