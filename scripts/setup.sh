#!/bin/bash
set -e

# Check if conda is installed
if command -v conda &> /dev/null; then
    echo "Conda is already installed"
else
    echo "Installing Miniconda..."
    # Create conda directory
    CONDA_DIR=$HOME/miniconda3
    mkdir -p $CONDA_DIR
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O $CONDA_DIR/miniconda.sh
    bash $CONDA_DIR/miniconda.sh -b -u -p $CONDA_DIR
    rm $CONDA_DIR/miniconda.sh

    # Initialize conda
    $CONDA_DIR/bin/conda init bash

    # Source bashrc to ensure conda is available in current shell
    source $HOME/.bashrc
    echo "Miniconda installed successfully!"
fi

# Configure conda channels
echo "Configuring conda channels..."
conda config --add channels omnia --add channels conda-forge

# Check if golf_env exists
if conda env list | grep -q "golf_env"; then
    echo "Environment golf_env already exists"
else
    # Create conda environment
    echo "Creating golf_env environment..."
    conda create --name golf_env python=3.10 -y
fi

# Get the path to the conda environment
CONDA_PREFIX=$(conda info --envs | grep golf_env | awk '{print $2}')
if [ -z "$CONDA_PREFIX" ]; then
    # Fallback method if the above doesn't work
    if [ -d "$HOME/miniconda3/envs/golf_env" ]; then
        CONDA_PREFIX="$HOME/miniconda3/envs/golf_env"
    else
        echo "Cannot find golf_env conda environment. Installation failed."
        exit 1
    fi
fi

echo "Using conda environment at: $CONDA_PREFIX"

# Install nablaDFT
echo "Installing nablaDFT..."
conda run -n golf_env pip install git+https://github.com/AIRI-Institute/nablaDFT.git@main

# Install required packages
echo "Installing required packages..."
conda install -y -n golf_env -c anaconda redis-py redis
if [ -f "../requirements.txt" ]; then # If a requirements.txt file exists in parent directory
    echo "Installing additional requirements from parent directory's requirements.txt..."
    conda run -n golf_env pip install -r ../requirements.txt
fi

echo "Setup completed successfully!"
echo "To activate the environment, run: conda activate golf_env"
