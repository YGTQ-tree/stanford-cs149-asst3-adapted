#!/usr/bin/env bash
# Install a CUDA toolkit (nvcc + cudart + CCCL/Thrust headers) into a mamba
# environment named "cuda". No root or system NVIDIA package is needed: the
# driver is already provided by the host / WSL2, we only need the compiler.
#
#   ./scripts/install_cuda.sh
#   CUDA_VERSION=12.9 CUDA_ENV=cuda ./scripts/install_cuda.sh
#
# Works on the local machine and on `ssh legion`. CUDA 12.9 is used because it
# supports both the local MX450 (sm_75) and the legion RTX 5060 (sm_120).
set -euo pipefail

CUDA_ENV="${CUDA_ENV:-cuda}"
CUDA_VERSION="${CUDA_VERSION:-12.9}"

if [ -x "${HOME}/miniforge3/envs/${CUDA_ENV}/bin/nvcc" ]; then
    echo "CUDA toolkit already installed: ${HOME}/miniforge3/envs/${CUDA_ENV}"
    "${HOME}/miniforge3/envs/${CUDA_ENV}/bin/nvcc" --version | tail -n 2
    exit 0
fi
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/nvcc" ] && [ "${CONDA_DEFAULT_ENV:-}" = "${CUDA_ENV}" ]; then
    echo "Already running inside the '${CUDA_ENV}' environment: ${CONDA_PREFIX}"
    exit 0
fi

MAMBA="${MAMBA:-}"
if [ -z "$MAMBA" ]; then
    for c in mamba micromamba conda; do
        if command -v "$c" >/dev/null 2>&1; then MAMBA="$c"; break; fi
    done
fi
if [ -z "$MAMBA" ]; then
    echo "No mamba/micromamba/conda found on PATH. Install miniforge first." >&2
    exit 1
fi

echo "Creating mamba environment '$CUDA_ENV' with CUDA ${CUDA_VERSION} using $MAMBA ..."
"$MAMBA" create -y -n "$CUDA_ENV" -c nvidia "cuda-version=${CUDA_VERSION}" \
    cuda-nvcc cuda-cudart-dev cuda-cccl

if [ ! -x "${HOME}/miniforge3/envs/${CUDA_ENV}/bin/nvcc" ]; then
    echo "ERROR: mamba finished but nvcc is not in ${HOME}/miniforge3/envs/${CUDA_ENV}/bin." >&2
    echo "If the log above mentions a corrupted package cache, try: mamba clean -a" >&2
    echo "or rerun with explicit channels:" >&2
    echo "  $MAMBA create -y -n $CUDA_ENV --override-channels -c conda-forge -c nvidia cuda-version=$CUDA_VERSION cuda-nvcc cuda-cudart-dev cuda-cccl" >&2
    exit 1
fi

echo
echo "Installed. Now run:  source ./scripts/env.sh"
