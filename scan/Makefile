EXECUTABLE := cudaScan

CU_FILES   := scan.cu
CC_FILES   := main.cpp

all: $(EXECUTABLE)

LOGS	   := logs

ARCH := $(shell uname -m)

OBJDIR=objs
CXXFLAGS=-O3 -Wall
include ../common/cuda.mk

LIBS := -lcudart

OBJS=$(OBJDIR)/main.o $(OBJDIR)/scan.o

.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *.ppm *~ $(EXECUTABLE) $(LOGS)

check_scan: default
				./checker.py scan

check_find_repeats: default
				./checker.py find_repeats

$(EXECUTABLE): dirs $(OBJS)
		$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(CUDA_LDFLAGS) $(LIBS)

$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@
