#! /bin/bash
# install_miniconda.sh: Installs Miniconda if it is not already installed.
#
# Usage: $0 [installation_directory]
#
# If no directory is provided, the default "$HOME/miniconda3" is used.

set -Eeuo pipefail

if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [installation_directory]"
    exit 1
fi

MINICONDA_DIR="${1:-$HOME/miniconda3}"
MINICONDA_INSTALLER="$MINICONDA_DIR/miniconda.sh"

if [ -x "$MINICONDA_DIR/bin/conda" ]; then
    echo "Miniconda is already installed at $MINICONDA_DIR."
else
    echo "Downloading and installing Miniconda into $MINICONDA_DIR..."
    mkdir -p "$MINICONDA_DIR"
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$MINICONDA_INSTALLER"
    bash "$MINICONDA_INSTALLER" -b -u -p "$MINICONDA_DIR"
    rm -f "$MINICONDA_INSTALLER"
    "$MINICONDA_DIR/bin/conda" init bash
fi