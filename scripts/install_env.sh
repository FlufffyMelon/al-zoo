#!/bin/bash -ex

set -Eeuo pipefail

ENV_NAME="golf_dft_env"
PYTHON_VERSION="3.12"

# Check if the environment already exists.
if conda info --envs | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Conda environment $ENV_NAME already exists."
else
    echo "Creating conda environment $ENV_NAME with Python $PYTHON_VERSION..."
    conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION" ase psi4 numpy=1. -c conda-forge/label/libint_dev -c conda-forge
    conda install -y -n "$ENV_NAME" -c anaconda redis-py redis
fi
