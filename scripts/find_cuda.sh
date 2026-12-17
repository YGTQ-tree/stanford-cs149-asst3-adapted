#!/bin/sh
# Print the CUDA toolkit root: the directory that contains bin/nvcc.
# Lookup order: $CUDA_HOME, the active conda/mamba environment,
# $HOME/miniforge3/envs/$CUDA_ENV (default name: cuda), and /usr/local/cuda.
set -u

candidates=""
[ -n "${CUDA_HOME:-}" ] && candidates="$candidates $CUDA_HOME"
[ -n "${CONDA_PREFIX:-}" ] && candidates="$candidates $CONDA_PREFIX"
for root in "${HOME}/miniforge3" "${HOME}/mambaforge" "${HOME}/miniconda3" "/opt/conda"; do
    candidates="$candidates $root/envs/${CUDA_ENV:-cuda}"
done
candidates="$candidates ${HOME}/.local/cuda /usr/local/cuda"

for dir in $candidates; do
    if [ -x "$dir/bin/nvcc" ]; then
        echo "$dir"
        exit 0
    fi
done

echo "find_cuda.sh: nvcc not found. Run ./scripts/install_cuda.sh (mamba) or set CUDA_HOME." >&2
exit 1
