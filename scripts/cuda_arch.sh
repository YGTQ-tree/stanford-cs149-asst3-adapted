#!/bin/sh
# Print the CUDA compute capability of the first NVIDIA GPU as a number
# without the dot, e.g. 7.5 -> 75, 12.0 -> 120.
# Set CUDA_ARCH yourself to override, e.g. CUDA_ARCH="75,120".
set -u

if [ -n "${CUDA_ARCH:-}" ]; then
    echo "$CUDA_ARCH"
    exit 0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')
    if [ -n "$cap" ]; then
        echo "$cap"
        exit 0
    fi
fi

echo "cuda_arch.sh: cannot detect the GPU. Run on the GPU machine or set CUDA_ARCH (e.g. 120)." >&2
exit 1
