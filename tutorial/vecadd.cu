// Minimal CUDA vector add, showing the full life cycle of a GPU program:
// allocate device memory, copy data to the GPU, launch a kernel, copy the
// result back, free device memory. Also times transfer+kernel and
// kernel-only separately, like Part 1 (saxpy) asks you to do.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "../common/CycleTimer.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(_err));                                  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

static double GBPerSec(int bytes, double sec) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) / sec;
}

int main(int argc, char** argv) {
    int n = (1 << 24);  // 16M floats = 64 MiB per array
    if (argc > 1) n = atoi(argv[1]);
    if (n <= 0) {
        fprintf(stderr, "usage: %s [n]\n", argv[0]);
        return 1;
    }

    float* h_a = new float[n];
    float* h_b = new float[n];
    float* h_c = new float[n];
    for (int i = 0; i < n; ++i) {
        h_a[i] = static_cast<float>(i % 100);
        h_b[i] = static_cast<float>((i * 7) % 50);
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_b, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_c, sizeof(float) * n));

    const int threadsPerBlock = 256;
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    const int bytesPerArray = static_cast<int>(sizeof(float)) * n;

    // 1) Time the whole process: copy inputs to GPU, run kernel, copy result back.
    double t0 = CycleTimer::currentSeconds();
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytesPerArray, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytesPerArray, cudaMemcpyHostToDevice));
    vecAdd<<<blocks, threadsPerBlock>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytesPerArray, cudaMemcpyDeviceToHost));
    double t1 = CycleTimer::currentSeconds();

    // 2) Time only the kernel. The launch is asynchronous, so we must wait
    //    with cudaDeviceSynchronize() before stopping the clock.
    double k0 = CycleTimer::currentSeconds();
    vecAdd<<<blocks, threadsPerBlock>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    double k1 = CycleTimer::currentSeconds();

    int bad = 0;
    for (int i = 0; i < n; ++i) {
        if (h_c[i] != h_a[i] + h_b[i]) ++bad;
    }
    printf("n=%d, blocks=%d, threads/block=%d\n", n, blocks, threadsPerBlock);
    printf("total (H2D + kernel + D2H): %.3f ms  [%.1f GB/s over %d bytes]\n",
           1000.0 * (t1 - t0), GBPerSec(3 * bytesPerArray, t1 - t0), 3 * bytesPerArray);
    printf("kernel only:                %.3f ms  [%.1f GB/s over %d bytes]\n",
           1000.0 * (k1 - k0), GBPerSec(3 * bytesPerArray, k1 - k0), 3 * bytesPerArray);
    printf("verification: %s (%d mismatches)\n", bad == 0 ? "OK" : "FAILED", bad);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    return bad == 0 ? 0 : 1;
}
