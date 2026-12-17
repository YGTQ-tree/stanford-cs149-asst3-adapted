EXECUTABLE := render

CU_FILES   := cudaRenderer.cu benchmark.cu

CU_DEPS    :=

CC_FILES   := main.cpp refRenderer.cpp \
              noise.cpp ppm.cpp sceneLoader.cpp

LOGS	   := logs

ARCH := $(shell uname -m)

OBJDIR=objs
CXXFLAGS=-O3 -Wall -g

# Interactive window (-i) only needs freeglut at build time. On a headless
# machine (e.g. ssh legion WSL2 without freeglut headers) we compile a stub
# instead so that file output (-f) and --check still work.
# Force a choice with `make USE_GL=0` or `make USE_GL=1`.
USE_GL ?= $(shell $(CXX) -E -x c++ -include GL/glut.h - </dev/null >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(USE_GL),1)
GL_SOURCE := display.cpp
GL_FLAGS  := -DUSE_GLUT
GL_LIBS   := -lGL -lglut
else
GL_SOURCE := display_stub.cpp
GL_FLAGS  :=
GL_LIBS   :=
endif

include ../common/cuda.mk
CXXFLAGS += $(GL_FLAGS)

LIBS := $(GL_LIBS) -lcudart

OBJS=$(OBJDIR)/main.o $(OBJDIR)/display.o $(OBJDIR)/benchmark.o $(OBJDIR)/refRenderer.o \
     $(OBJDIR)/cudaRenderer.o $(OBJDIR)/noise.o $(OBJDIR)/ppm.o $(OBJDIR)/sceneLoader.o

.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *~ $(EXECUTABLE) $(LOGS)

check:	default
		./checker.py

$(EXECUTABLE): dirs $(OBJS)
		$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(CUDA_LDFLAGS) $(LIBS)

$(OBJDIR)/display.o: $(GL_SOURCE) display.cpp display_stub.cpp
		$(CXX) $(GL_SOURCE) $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@
