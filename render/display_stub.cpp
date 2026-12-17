// Headless replacement for display.cpp.
// Used when the freeglut development headers are not installed (for example
// on `ssh legion`), so the renderer can still be built for file output (-f)
// and correctness checks (-c). Built by `make USE_GL=0`.
#include <cstdio>

#include "circleRenderer.h"

void startRendererWithDisplay(CircleRenderer* /*renderer*/) {
    fprintf(stderr,
            "Interactive display (-i) is not available in this headless build.\n"
            "Run without -i to write output_0000.ppm, or install freeglut\n"
            "(sudo apt install freeglut3-dev) and rebuild with `make USE_GL=1`.\n");
}
