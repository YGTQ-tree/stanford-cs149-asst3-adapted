EXECUTABLE := cudaSaxpy

CU_FILES   := saxpy.cu
CC_FILES   := main.cpp

ARCH := $(shell uname -m)

OBJDIR=objs
CXXFLAGS=-O3 -Wall
include ../common/cuda.mk

LIBS := -lcudart

OBJS=$(OBJDIR)/main.o $(OBJDIR)/saxpy.o

.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *.ppm *~ $(EXECUTABLE)

$(EXECUTABLE): dirs $(OBJS)
		$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(CUDA_LDFLAGS) $(LIBS)

$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@
