#include <cstdio>

#include <cuda_runtime.h>

// A __global__ function is a CUDA kernel: it runs on the GPU, once per
// thread. The runtime creates blockDim.x threads per block and
// gridDim.x blocks; every thread runs the same code with a different
// (blockIdx, threadIdx).
__global__ void printThreadIds() {
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;
    printf("  block %2d, thread %2d -> global id %2d\n",
           blockIdx.x, threadIdx.x, globalId);
}

int main() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("Found %d CUDA device(s)\n", deviceCount);

    for (int d = 0; d < deviceCount; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        printf("Device %d: %s\n", d, p.name);
        printf("  compute capability: %d.%d  (compile for sm_%d%d)\n",
               p.major, p.minor, p.major, p.minor);
        printf("  streaming multiprocessors (SMs): %d\n", p.multiProcessorCount);
        printf("  global memory: %.0f MiB\n", p.totalGlobalMem / (1024.0 * 1024.0));
        printf("  shared memory per block: %.1f KiB\n", p.sharedMemPerBlock / 1024.0);
        printf("  max threads per block: %d, warp size: %d\n",
               p.maxThreadsPerBlock, p.warpSize);
    }

    printf("\nLaunching <<<2, 4>>> = 2 blocks x 4 threads = 8 threads:\n");
    printThreadIds<<<2, 4>>>();

    // Kernel launches are asynchronous. cudaDeviceSynchronize waits for the
    // kernel to finish, and also reports any launch/runtime error from it.
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("Note: the 8 lines above may appear in any order.\n");
    printf("Threads are concurrent; never rely on their listing order.\n");
    return 0;
}
