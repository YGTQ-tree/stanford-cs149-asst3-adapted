# Shared CUDA configuration for the three subdirectories.
# Usage from saxpy/Makefile, scan/Makefile, render/Makefile, tutorial/Makefile:
#     include ../common/cuda.mk
# The Makefiles then use $(NVCC), $(NVCCFLAGS), $(CUDA_LDFLAGS).
#
# Override knobs:
#   CUDA_HOME=/path/to/toolkit   (default: auto-detected by scripts/find_cuda.sh)
#   CUDA_ARCH=120                (default: auto-detected from nvidia-smi)
#   CUDA_ARCH=75,120             (one gencode flag per architecture)

REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)

CUDA_HOME ?= $(shell $(REPO_ROOT)/scripts/find_cuda.sh 2>/dev/null)
ifeq ($(strip $(CUDA_HOME)),)
$(error CUDA toolkit not found. Run ./scripts/install_cuda.sh once, or export CUDA_HOME=/path/to/cuda)
endif

NVCC ?= $(CUDA_HOME)/bin/nvcc

# Conda puts libraries in lib/, system packages in lib64/.
CUDA_LIB ?= $(firstword $(wildcard $(CUDA_HOME)/lib64 $(CUDA_HOME)/lib))

comma := ,
CUDA_ARCH ?= $(shell $(REPO_ROOT)/scripts/cuda_arch.sh 2>/dev/null)
ifeq ($(strip $(CUDA_ARCH)),)
$(error Cannot detect the GPU architecture. Run on the GPU machine or export CUDA_ARCH=120)
endif

CUDA_GENCODE := $(foreach a,$(subst $(comma), ,$(CUDA_ARCH)),-gencode arch=compute_$(a),code=sm_$(a))

NVCCFLAGS ?= -O3 -m64
NVCCFLAGS += -std=c++17 $(CUDA_GENCODE)

CXXFLAGS += -std=c++17

# Keep the runtime library path in the executable so ./render, ./cudaScan
# and ./cudaSaxpy also work without sourcing scripts/env.sh first.
# g++ takes -Wl,-rpath; nvcc (when it does the linking itself) wants -Xlinker.
CUDA_LDFLAGS      := -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB)
CUDA_NVCC_LDFLAGS := -L$(CUDA_LIB) -Xlinker -rpath,$(CUDA_LIB)
