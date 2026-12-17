// A tiny histogram to make the atomicity problem visible.
// Many threads increment the same bin; `bins[value]++` is a read, an add,
// and a write that another thread can interleave with, so updates are lost.
// atomicAdd performs the whole read-modify-write indivisibly.
// (This is exactly the problem shadePixel() has in Part 3, plus the extra
// ordering requirement between circles.)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define BINS 16

__global__ void histNaive(const int* values, int n, int* bins) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bins[values[i]]++;  // BUG: race between threads updating the same bin
    }
}

__global__ void histAtomic(const int* values, int n, int* bins) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(&bins[values[i]], 1);
    }
}

int main(int argc, char** argv) {
    int n = (argc > 1) ? atoi(argv[1]) : (1 << 22);
    if (n <= 0) {
        fprintf(stderr, "usage: %s [n]\n", argv[0]);
        return 1;
    }

    int* h_values = new int[n];
    int expected[BINS] = {0};
    unsigned seed = 12345u;
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        h_values[i] = static_cast<int>((seed >> 16) % BINS);
        expected[h_values[i]]++;
    }

    int *d_values = nullptr, *d_bins = nullptr;
    cudaError_t err = cudaMalloc(&d_values, sizeof(int) * n);
    if (err == cudaSuccess) err = cudaMalloc(&d_bins, sizeof(int) * BINS);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(d_values, h_values, sizeof(int) * n, cudaMemcpyHostToDevice);

    const int threadsPerBlock = 256;
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    int result[BINS];

    // --- Naive version: lost updates ---
    cudaMemset(d_bins, 0, sizeof(int) * BINS);
    histNaive<<<blocks, threadsPerBlock>>>(d_values, n, d_bins);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "naive kernel failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(result, d_bins, sizeof(int) * BINS, cudaMemcpyDeviceToHost);
    int naiveSum = 0, naiveWrong = 0;
    for (int b = 0; b < BINS; ++b) {
        naiveSum += result[b];
        if (result[b] != expected[b]) ++naiveWrong;
    }
    printf("naive  (bins[value]++): sum=%d (expected %d), wrong bins=%d/%d\n",
           naiveSum, n, naiveWrong, BINS);
    printf("  counts: ");
    for (int b = 0; b < BINS; ++b) printf(" %d", result[b]);
    printf("\n");

    // --- Atomic version: correct ---
    cudaMemset(d_bins, 0, sizeof(int) * BINS);
    histAtomic<<<blocks, threadsPerBlock>>>(d_values, n, d_bins);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "atomic kernel failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(result, d_bins, sizeof(int) * BINS, cudaMemcpyDeviceToHost);
    int atomicSum = 0, atomicWrong = 0;
    for (int b = 0; b < BINS; ++b) {
        atomicSum += result[b];
        if (result[b] != expected[b]) ++atomicWrong;
    }
    printf("atomic (atomicAdd):     sum=%d (expected %d), wrong bins=%d/%d\n",
           atomicSum, n, atomicWrong, BINS);
    printf("  counts: ");
    for (int b = 0; b < BINS; ++b) printf(" %d", result[b]);
    printf("\n");

    cudaFree(d_values);
    cudaFree(d_bins);
    delete[] h_values;

    if (atomicWrong == 0 && atomicSum == n) {
        printf("atomicAdd is correct. Note: atomicAdd does not preserve any\n"
               "order between threads -- Part 3 needs BOTH atomicity AND order.\n");
        return 0;
    }
    printf("atomic version failed (unexpected!)\n");
    return 1;
}
