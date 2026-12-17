EXECUTABLES := hello vecadd race

CXXFLAGS := -O3 -Wall
include ../common/cuda.mk

.PHONY: all clean

all: $(EXECUTABLES)

%: %.cu
		$(NVCC) $(NVCCFLAGS) $< -o $@ $(CUDA_NVCC_LDFLAGS)

clean:
		rm -f $(EXECUTABLES) *.o
