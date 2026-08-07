#!/usr/bin/env bash
# Deploy and run DFT workers on CPU machines.
#
# Run from your LOCAL machine (VPN up). For each CPU machine this script:
#   1. Provisions SSH key + config for sr006 (idempotent)
#   2. Installs miniconda if missing
#   3. Creates conda env golf_dft_env if missing
#   4. Copies the 3 worker source files (no repo clone needed)
#   5. Opens a persistent SSH tunnel  worker:6381 → sr006:6380
#   6. Starts DFT workers under supervisord
#
# Usage:
#   ./deploy_workers.sh                       # full deploy on all hosts
#   ./deploy_workers.sh 192.168.16.78         # full deploy on one host
#   ./deploy_workers.sh --status              # check workers + tunnel
#   ./deploy_workers.sh --stop                # stop workers + tunnel
#   ./deploy_workers.sh --logs [HOST]         # tail worker logs
#   ./deploy_workers.sh -n 12 -t 8            # 12 workers × 8 threads
#   ./deploy_workers.sh -u jovyan ...         # override SSH user
#   ./deploy_workers.sh -w vasp_worker.py     # run VASP instead of psi4
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"

# ── Config ────────────────────────────────────────────────────────────────
SSH_USER="${SSH_USER:-semenchuk}"
INVENTORY="${INVENTORY:-$HERE/hosts.ini}"

# sr006 connection (for SSH provisioning + tunnel)
SR006_KEY_LOCAL="${SR006_KEY_LOCAL:-$HOME/.ssh/mlspace_private_key_sr006.txt}"
SR006_KEY_REMOTE="mlspace_private_key_sr006.txt"
SR006_HOSTNAME="${SR006_HOSTNAME:-ssh-sr006-jupyter.ai.cloud.ru}"
SR006_SSH_USER="${SR006_SSH_USER:-golf-server.ai0001053-00274}"
SR006_SSH_PORT="${SR006_SSH_PORT:-2222}"
REDIS_ALIAS="${REDIS_ALIAS:-sr006}"

# Worker settings
REMOTE_REDIS_PORT="${REMOTE_REDIS_PORT:-6380}"  # Redis port on sr006
LOCAL_REDIS_PORT="${LOCAL_REDIS_PORT:-6381}"     # tunneled port on the CPU machine
NUM_WORKERS="${NUM_WORKERS:-12}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-8}"
DFT_TIMEOUT="${DFT_TIMEOUT:-1200}"
PSI4_MEMORY="${PSI4_MEMORY:-8 GB}"
CONDA_ENV="${CONDA_ENV:-golf_dft_env}"

# Which oracle the workers run: worker.py (psi4, molecular) or vasp_worker.py
# (VASP, periodic). VASP_* are only consumed by vasp_worker.py.
WORKER_SCRIPT="${WORKER_SCRIPT:-worker.py}"
VASP_BIN="${VASP_BIN:-/tmp/vasp.6.4.0/bin/vasp_std}"
VASP_MPI_LAUNCHER="${VASP_MPI_LAUNCHER:-mpiexec}"
# Directory *containing* potpaw_PBE: ASE looks up
# $VASP_PP_PATH/potpaw_PBE/<element>/POTCAR.
VASP_PP_PATH="${VASP_PP_PATH:-/home/workspace}"
# Brillouin-zone sampling, A^-1. Must match the training labels.
VASP_KSPACING="${VASP_KSPACING:-0.22}"

ACTION="deploy"
HOSTS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --status)       ACTION="status";  shift ;;
        --stop)         ACTION="stop";    shift ;;
        --logs)         ACTION="logs";    shift ;;
        --deploy)       ACTION="deploy";  shift ;;
        -u|--user)      SSH_USER="$2";    shift 2 ;;
        -i|--inventory) INVENTORY="$2";   shift 2 ;;
        -n|--num)       NUM_WORKERS="$2"; shift 2 ;;
        -t|--threads)   THREADS_PER_WORKER="$2"; shift 2 ;;
        -w|--worker)    WORKER_SCRIPT="$2"; shift 2 ;;
        -h|--help)      sed -n '2,19p' "$0"; exit 0 ;;
        -*)             echo "Unknown option: $1" >&2; exit 1 ;;
        *)              HOSTS+=("$1");    shift ;;
    esac
done

# ── Parse inventory if no hosts given on CLI ─────────────────────────────
if [[ ${#HOSTS[@]} -eq 0 ]]; then
    if [[ ! -f "$INVENTORY" ]]; then
        echo "ERROR: inventory not found: $INVENTORY" >&2; exit 1
    fi
    while IFS= read -r line; do
        HOSTS+=("$line")
    done < <(awk '
        /^[[:space:]]*\[/ { insec = ($0 ~ /^[[:space:]]*\[cpu_workers\][[:space:]]*$/); next }
        insec {
            sub(/#.*/, "")
            gsub(/^[[:space:]]+|[[:space:]]+$/, "")
            if (length($0)) print
        }
    ' "$INVENTORY")
fi

if [[ ${#HOSTS[@]} -eq 0 ]]; then
    echo "No worker hosts found." >&2; exit 1
fi

# ── Source files to copy ─────────────────────────────────────────────────
SRC_DIR="$REPO_ROOT/distributed_dft"
WORKER_FILES=(dft_client.py "$WORKER_SCRIPT" utils.py __init__.py)
ENV_FILE="$HERE/worker_env.yml"

for f in "${WORKER_FILES[@]}"; do
    if [[ ! -f "$SRC_DIR/$f" ]]; then
        if [[ "$f" == "__init__.py" ]]; then
            touch "$SRC_DIR/$f"
        else
            echo "ERROR: missing source file: $SRC_DIR/$f" >&2; exit 1
        fi
    fi
done

if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: missing env file: $ENV_FILE" >&2; exit 1
fi

# ── Helper: run a command on a remote host ───────────────────────────────
remote() {
    local user="$1" host="$2"; shift 2
    ssh -o ConnectTimeout=15 -o BatchMode=yes "${user}@${host}" "$@"
}

# ── Step 1: Provision SSH key + config for sr006 ────────────────────────
provision_ssh() {
    local user="$1" host="$2"

    echo "[$host] Checking SSH prerequisites for sr006..."
    local missing
    missing=$(remote "$user" "$host" bash -s <<'CHECKEOF'
missing=""
[ -f ~/.ssh/mlspace_private_key_sr006.txt ] || missing="${missing}key "
grep -q "Host sr006" ~/.ssh/config 2>/dev/null || missing="${missing}config "
echo "$missing"
CHECKEOF
    ) || { echo "[$host] Cannot SSH in — skipping"; return 1; }

    missing="$(echo "$missing" | xargs)"
    if [[ -z "$missing" ]]; then
        echo "[$host] SSH prerequisites OK"
        return 0
    fi

    if [[ "$missing" == *"key"* ]]; then
        if [[ ! -f "$SR006_KEY_LOCAL" ]]; then
            echo "[$host] ERROR: local key not found at $SR006_KEY_LOCAL" >&2; return 1
        fi
        echo "[$host] Copying SSH key..."
        remote "$user" "$host" "mkdir -p ~/.ssh && chmod 700 ~/.ssh"
        scp -o BatchMode=yes "$SR006_KEY_LOCAL" "${user}@${host}:~/.ssh/${SR006_KEY_REMOTE}"
        remote "$user" "$host" "chmod 600 ~/.ssh/${SR006_KEY_REMOTE}"
    fi

    if [[ "$missing" == *"config"* ]]; then
        echo "[$host] Adding sr006 SSH config entry..."
        remote "$user" "$host" "mkdir -p ~/.ssh && cat >> ~/.ssh/config && chmod 600 ~/.ssh/config" <<CONFEOF

Host ${REDIS_ALIAS}
    Hostname ${SR006_HOSTNAME}
    User ${SR006_SSH_USER}
    Port ${SR006_SSH_PORT}
    IdentityFile ~/.ssh/${SR006_KEY_REMOTE}
    IdentitiesOnly yes
    HostkeyAlgorithms +ssh-rsa
    StrictHostKeyChecking accept-new
    ForwardAgent yes
CONFEOF
    fi

    echo "[$host] SSH setup complete"
}

# ── Step 2: Install miniconda ────────────────────────────────────────────
install_miniconda() {
    local user="$1" host="$2"

    echo "[$host] Checking miniconda..."
    remote "$user" "$host" bash -s <<'MCEOF'
MINICONDA_DIR="$HOME/miniconda3"
if [ -x "$MINICONDA_DIR/bin/conda" ]; then
    echo "miniconda already installed"
    exit 0
fi
echo "Installing miniconda..."
mkdir -p "$MINICONDA_DIR"
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$MINICONDA_DIR/miniconda.sh"
bash "$MINICONDA_DIR/miniconda.sh" -b -u -p "$MINICONDA_DIR"
rm -f "$MINICONDA_DIR/miniconda.sh"
"$MINICONDA_DIR/bin/conda" init bash
echo "miniconda installed"
MCEOF
}

# ── Step 3: Create conda env ────────────────────────────────────────────
create_conda_env() {
    local user="$1" host="$2"

    echo "[$host] Copying worker_env.yml..."
    scp -o BatchMode=yes "$ENV_FILE" "${user}@${host}:~/worker_env.yml"

    echo "[$host] Checking conda env ${CONDA_ENV}..."
    remote "$user" "$host" bash -s -- "$CONDA_ENV" <<'ENVEOF'
CONDA_ENV="$1"
eval "$($HOME/miniconda3/bin/conda shell.bash hook 2>/dev/null)"

# Accept conda TOS (idempotent)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

if conda info --envs | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "env $CONDA_ENV already exists"
else
    echo "Creating env $CONDA_ENV (this takes a while)..."
    conda env create -f ~/worker_env.yml
    echo "env $CONDA_ENV created"
fi

# Ensure supervisor is installed (old envs may lack it)
CONDA_PIP="$HOME/miniconda3/envs/$CONDA_ENV/bin/pip"
if ! "$HOME/miniconda3/envs/$CONDA_ENV/bin/supervisord" --help >/dev/null 2>&1; then
    echo "Installing supervisor..."
    "$CONDA_PIP" install -q supervisor
fi
ENVEOF
}

# ── Step 4: Copy worker files ───────────────────────────────────────────
copy_worker_files() {
    local user="$1" host="$2"

    echo "[$host] Creating deploy directory..."
    remote "$user" "$host" "mkdir -p ~/dft_worker/distributed_dft ~/dft_worker/logs"

    echo "[$host] Copying worker files..."
    for f in "${WORKER_FILES[@]}"; do
        scp -o BatchMode=yes "$SRC_DIR/$f" "${user}@${host}:~/dft_worker/distributed_dft/$f"
    done
}

# ── Step 5: Generate configs + start everything ─────────────────────────
gen_and_start() {
    local user="$1" host="$2"

    echo "[$host] Writing supervisord.conf..."
    # Generate supervisord.conf: tunnel + N workers
    {
        cat <<SCONF
[supervisord]
logfile=%(here)s/logs/supervisord.log
pidfile=%(here)s/supervisord.pid
childlogdir=%(here)s/logs
directory=%(here)s

[supervisorctl]
serverurl=unix://%(here)s/supervisord.sock

[unix_http_server]
file=%(here)s/supervisord.sock

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface

[program:redis_tunnel]
command=ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o BatchMode=yes -L ${LOCAL_REDIS_PORT}:localhost:${REMOTE_REDIS_PORT} ${REDIS_ALIAS}
autostart=true
autorestart=true
startretries=999
startsecs=5
redirect_stderr=true
stdout_logfile=%(here)s/logs/tunnel.log
stdout_logfile_maxbytes=10MB

SCONF
        for ((i=1; i<=NUM_WORKERS; i++)); do
            cat <<PROG
[program:dft_worker_${i}]
command=%(here)s/run_worker.sh ${i} ${THREADS_PER_WORKER} ${LOCAL_REDIS_PORT} ${DFT_TIMEOUT}
directory=%(here)s
autostart=true
autorestart=true
startretries=10
startsecs=5
stopwaitsecs=30
redirect_stderr=true
stdout_logfile=%(here)s/logs/worker_${i}.log
stdout_logfile_maxbytes=50MB
stdout_logfile_backups=3

PROG
        done
    } | remote "$user" "$host" "cat > ~/dft_worker/supervisord.conf"

    echo "[$host] Writing run_worker.sh..."
    cat <<RUNNER | remote "$user" "$host" "cat > ~/dft_worker/run_worker.sh && chmod +x ~/dft_worker/run_worker.sh"
#!/usr/bin/env bash
set -euo pipefail
WORKER_ID="\$1"; THREADS="\$2"; REDIS_PORT="\$3"; TIMEOUT="\$4"
DEPLOY_DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"

eval "\$(\$HOME/miniconda3/bin/conda shell.bash hook 2>/dev/null)"
conda activate ${CONDA_ENV}

export PSI4_SCRATCH_DIR="\$DEPLOY_DIR/scratch/dft_worker_\${WORKER_ID}"
# Scratch lives on disk, not /dev/shm. Clear leftovers from a previous
# (possibly crashed) incarnation of this worker before starting.
rm -rf "\$PSI4_SCRATCH_DIR"
mkdir -p "\$PSI4_SCRATCH_DIR"
export PSI4_MEMORY="${PSI4_MEMORY}"
export PYTHONPATH="\$DEPLOY_DIR"

# Consumed by vasp_worker.py; harmless for the psi4 worker.
export VASP_BIN="${VASP_BIN}"
export VASP_MPI_LAUNCHER="${VASP_MPI_LAUNCHER}"
export VASP_PP_PATH="${VASP_PP_PATH}"
export VASP_KSPACING="${VASP_KSPACING}"

# Cap thread pools for the client process and any child it spawns, so BLAS/OpenMP
# honour the per-worker budget from import time (prevents CPU oversubscription).
export OMP_NUM_THREADS="\$THREADS"
export MKL_NUM_THREADS="\$THREADS"
export OPENBLAS_NUM_THREADS="\$THREADS"
export NUMEXPR_NUM_THREADS="\$THREADS"
export VECLIB_MAXIMUM_THREADS="\$THREADS"

exec python "\$DEPLOY_DIR/distributed_dft/dft_client.py" \\
    --redis-host localhost \\
    --redis-port "\$REDIS_PORT" \\
    --num-threads "\$THREADS" \\
    --timeout "\$TIMEOUT" \\
    --client-id "\$WORKER_ID" \\
    --client-dir "\$DEPLOY_DIR/scratch" \\
    --log-dir "\$DEPLOY_DIR/logs" \\
    --dft-script "\$DEPLOY_DIR/distributed_dft/${WORKER_SCRIPT}"
RUNNER

    echo "[$host] Starting supervisord..."
    remote "$user" "$host" bash -s -- "$CONDA_ENV" <<'STARTEOF'
CONDA_ENV="$1"
CONDA_BIN="$HOME/miniconda3/envs/$CONDA_ENV/bin"
cd ~/dft_worker

if [ -f supervisord.pid ] && kill -0 "$(cat supervisord.pid)" 2>/dev/null; then
    echo "supervisord already running — reloading and restarting..."
    "$CONDA_BIN/supervisorctl" -c supervisord.conf reread
    "$CONDA_BIN/supervisorctl" -c supervisord.conf update
    "$CONDA_BIN/supervisorctl" -c supervisord.conf restart all
else
    rm -f supervisord.pid supervisord.sock
    "$CONDA_BIN/supervisord" -c supervisord.conf
    echo "supervisord started"
fi

sleep 3
"$CONDA_BIN/supervisorctl" -c supervisord.conf status
STARTEOF
}

# ── Action handlers ──────────────────────────────────────────────────────
do_deploy() {
    local user="$1" host="$2"
    provision_ssh   "$user" "$host" || return 1
    install_miniconda "$user" "$host" || return 1
    create_conda_env "$user" "$host" || return 1
    copy_worker_files "$user" "$host" || return 1
    gen_and_start   "$user" "$host" || return 1
}

do_status() {
    local user="$1" host="$2"
    remote "$user" "$host" bash -s -- "$CONDA_ENV" <<'STATUSEOF'
CONDA_ENV="$1"
CONDA_BIN="$HOME/miniconda3/envs/$CONDA_ENV/bin"
cd ~/dft_worker 2>/dev/null || { echo "deploy dir not found"; exit 1; }
if [ -f supervisord.pid ] && kill -0 "$(cat supervisord.pid)" 2>/dev/null; then
    "$CONDA_BIN/supervisorctl" -c supervisord.conf status
else
    echo "supervisord not running"
fi
STATUSEOF
}

do_stop() {
    local user="$1" host="$2"
    remote "$user" "$host" bash -s -- "$CONDA_ENV" <<'STOPEOF'
CONDA_ENV="$1"
CONDA_BIN="$HOME/miniconda3/envs/$CONDA_ENV/bin"
cd ~/dft_worker 2>/dev/null || { echo "deploy dir not found"; exit 0; }
if [ -f supervisord.pid ] && kill -0 "$(cat supervisord.pid)" 2>/dev/null; then
    "$CONDA_BIN/supervisorctl" -c supervisord.conf stop all
    "$CONDA_BIN/supervisorctl" -c supervisord.conf shutdown
    echo "supervisord stopped"
else
    echo "supervisord was not running"
fi
STOPEOF
}

do_logs() {
    local user="$1" host="$2"
    echo "[$host] Last 30 lines from each worker:"
    remote "$user" "$host" bash -s <<'LOGSEOF'
cd ~/dft_worker/logs 2>/dev/null || { echo "no logs dir"; exit 1; }
for f in *-client-*.log; do
    [ -f "$f" ] || continue
    echo "=== $f ==="
    tail -30 "$f"
    echo ""
done
echo "=== tunnel.log ==="
tail -10 tunnel.log 2>/dev/null || echo "(empty)"
LOGSEOF
}

# ── Main ─────────────────────────────────────────────────────────────────
echo "Action: ${ACTION}   user: ${SSH_USER}"
echo "Workers: ${NUM_WORKERS} × ${THREADS_PER_WORKER} threads"
echo "Tunnel:  localhost:${LOCAL_REDIS_PORT} → ${REDIS_ALIAS}:${REMOTE_REDIS_PORT}"
echo "──────────────────────────────────────────────────────────────────────"

rc=0
for host in "${HOSTS[@]}"; do
    echo ""
    echo "══ ${host} ══"
    case "$ACTION" in
        deploy) do_deploy "$SSH_USER" "$host" || rc=1 ;;
        status) do_status "$SSH_USER" "$host" || rc=1 ;;
        stop)   do_stop   "$SSH_USER" "$host" || rc=1 ;;
        logs)   do_logs   "$SSH_USER" "$host" || rc=1 ;;
    esac
done

exit "$rc"
