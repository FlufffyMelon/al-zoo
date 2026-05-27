#! /bin/bash
# setup_dft_host.sh: Installs Miniconda and the DFT environment.
#
# Usage: $0 [-m <miniconda_installation_directory>]

set -Eeuo pipefail

usage() {
    echo "Usage: $0 [-m <miniconda_installation_directory>]"
    exit 1
}

# Default environment name
ENV_NAME="golf_dft_env"

# Set default Miniconda directory
MINICONDA_DIR="$HOME/miniconda3"

# Process command line options
while getopts ":m:" opt; do
    case $opt in
        m)
            MINICONDA_DIR="$OPTARG"
            ;;
        \?)
            echo "Invalid option: -$OPTARG" >&2
            usage
            ;;
        :)
            echo "Option -$OPTARG requires an argument." >&2
            usage
            ;;
    esac
done
shift $((OPTIND - 1))

# No positional arguments are expected
if [ "$#" -ne 0 ]; then
    usage
fi

# Determine the script directory so that relative paths work reliably.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Installing Miniconda..."
"$SCRIPT_DIR/install_miniconda.sh" "$MINICONDA_DIR"

# Reload shell environment to source conda functions.
echo "Sourcing conda profile..."
source "$MINICONDA_DIR/etc/profile.d/conda.sh"

echo "Installing environment packages..."
"$SCRIPT_DIR/install_env.sh"