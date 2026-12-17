# Part 1：CUDA 热身 1 —— SAXPY（5 分）

> 根目录 [README](../README.md) 有环境搭建和远程 legion 工作流。本页假定你已经按根目录说明执行过 `source ./scripts/env.sh`。

## 要做什么

`saxpy` 计算 `result = alpha * x + y`，三个数组各有 N 个 float。起始代码已经把 GPU 上的 kernel 写好了：

```cpp
// saxpy.cu
__global__ void saxpy_kernel(int N, float alpha, float* x, float* y, float* result) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N)
        result[index] = alpha * x[index] + y[index];
}
```

你只需要补全 host 侧的 `saxpyCuda()`：分配显存、拷贝输入、启动 kernel、拷贝结果回来、释放显存，并加上 **kernel-only** 的计时。代码里有 `// CS149 TODO` 标记。

先跑一遍熟悉的 CPU 版（Assignment 1 的 Program 5）作对比：在 Assignment 1 的 `prog5_saxpy/` 里 `make && ./saxpy`，记下它打印的 GB/s。

## 代码导览

| 文件 | 作用 |
|---|---|
| `main.cpp` | 生成 N 个元素（默认 100M）、调用 `saxpyCuda()` 三次（取性能之类由你打印） |
| `saxpy.cu` | kernel（已写好）、`saxpyCuda()`（你要补全）、`printCudaInfo()`（打印 GPU 信息） |
| `CycleTimer.h` | 秒级计时器 `CycleTimer::currentSeconds()` |
| `Makefile` | 使用 `../common/cuda.mk` 自动找 nvcc 和 GPU 架构 |

## 构建与运行

```bash
cd saxpy
make
./cudaSaxpy                 # 默认 N = 100,000,000
./cudaSaxpy -n 20000000     # 本机 MX450 只有 2 GB 显存，建议用 20M 做实验
./cudaSaxpy --help
```

- **legion（RTX 5060 8 GB）**：默认 100M 没问题（每个数组 400 MB，设备上 3 个数组 1.2 GB）。
- **本机（MX450 2 GB）**：100M 可能因为桌面/其他进程占用而 `out of memory`；用 `-n 20000000`（3 × 80 MB）即可。报告时写清楚 N。
- 程序会打印 `Found 1 CUDA devices ...` 和每次运行的 `Effective BW by CUDA saxpy: ... ms [ ... GB/s]`。
- `GBPerSec()` 用 1024³ 作为 1 GB（GiB），和显卡规格里的十进制 GB/s 略有差别，写报告时说明即可。

## 五步补全 `saxpyCuda`

把 TODO 按顺序填上：

```cpp
// 1. 在 GPU 上分配三块内存
cudaMalloc(&device_x,      N * sizeof(float));
cudaMalloc(&device_y,      N * sizeof(float));
cudaMalloc(&device_result, N * sizeof(float));

// 2. 把输入拷到 GPU（x 和 y 要拷；result 会被 kernel 覆盖，拷不拷都行）
cudaMemcpy(device_x, xarray, N * sizeof(float), cudaMemcpyHostToDevice);
cudaMemcpy(device_y, yarray, N * sizeof(float), cudaMemcpyHostToDevice);

// 3. kernel 已经在下面启动了，不用改

// 4. kernel 结束后把结果拷回 CPU
cudaMemcpy(resultarray, device_result, N * sizeof(float), cudaMemcpyDeviceToHost);

// 5. 释放显存
cudaFree(device_x);
cudaFree(device_y);
cudaFree(device_result);
```

每一处都建议检查返回值。最简单的写法：

```cpp
cudaError_t err = cudaMalloc(&device_x, N * sizeof(float));
if (err != cudaSuccess) {
    fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(err));
    exit(1);
}
```

或者像根目录「捕获 CUDA 错误」一节那样写一个 `CUDA_CHECK` / `cudaCheckError` 宏包住所有调用（注意：kernel 启动本身不能直接包，它的错误在下一次 `cudaDeviceSynchronize()` 或 `cudaMemcpy()` 时才报告）。

**注意计时区间**：起始代码的 `startTime` 在分配显存之后，`endTime` 在拷贝结果回来之后，所以它测量的是“拷贝到 GPU + kernel + 拷回 CPU”的整个过程。`cudaMemcpy` 返回时传输已经完成，不需要在它之后额外同步。

### 加上 kernel-only 计时

你需要在 kernel 启动前后加计时，并且**在停止计时前调用 `cudaDeviceSynchronize()`**：

```cpp
double kernelStart = CycleTimer::currentSeconds();
saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
cudaDeviceSynchronize();
double kernelEnd = CycleTimer::currentSeconds();
```

如果不加 `cudaDeviceSynchronize()`，你测到的只是把 kernel 放进队列的 API 开销（微秒级，快得不正常）。

然后自己打印一行，比如：

```cpp
double kernelDuration = kernelEnd - kernelStart;
printf("Kernel only: %.3f ms\t\t[%.3f GB/s]\n", 1000.f * kernelDuration, GBPerSec(totalBytes, kernelDuration));
```

## 要回答的问题

**Question 1.** 与 Assignment 1 Program 5 的串行 CPU 版 SAXPY 相比，你观察到的性能如何？（把两边的 GB/s 都列出来，写清楚 N、机器和编译方式。）

**Question 2.** 比较并解释两组计时器给出的结果（只计 kernel vs 计整个“拷入 + kernel + 拷回”）。测得的带宽数值是否与机器各部件的标称带宽**大致**相符？

提示：

- 查一下你的 GPU 的显存带宽规格（legion 是 RTX 5060 Laptop 8 GB，本机是 MX450 2 GB；NVIDIA 官网或 TechPowerUp 的规格页面都可以）。再查主机到 GPU 的互连带宽：在 WSL2/笔记本上这取决于 PCIe 版本和通道数，实际可达带宽通常远低于理论值，而且 WSL2 的拷贝路径会额外经过虚拟化层。
- 从总时间可以推算“主机↔设备拷贝”占了多少、kernel 占了多少：
  - kernel-only 的 GB/s 应该接近 GPU 显存带宽的量级（受 kernel 效率和 ECC 等影响）。
  - 整体计时的 GB/s 会被 PCIe 拷贝拖低。
- 原题在 AWS T4（显存带宽约 320 GB/s）上，整体测得的有效带宽约 5.3 GB/s；如果使用 pinned host memory（`cudaMallocHost`），拷贝会更快，因为你当前用的是普通 pageable 内存。可以选做：改成 pinned memory 再测一次并解释变化。
- 注意 `totalBytes = 3 * N * sizeof(float)`：读 x、读 y、写 result，各 4N 字节。

## 常见错误

- 只计 kernel 时间但**没有** `cudaDeviceSynchronize()` → 时间约等于 0。
- `cudaMemcpy` 方向写反（`HostToDevice` / `DeviceToHost`）。
- 忘记 `cudaFree`（不影响正确性，但属于内存泄漏；大 N 多跑几次会失败）。
- 给 kernel 传 host 指针 → GPU 访问非法地址或结果全错。
- 以为 `cudaMemcpy` 需要额外同步：不需要，它是同步的（默认流、普通内存）。
- 忘记 `if (err != cudaSuccess)`，程序“跑完了”但结果是错的或 kernel 根本没执行。
- 在 MX450 上直接用默认的 100M 导致 `out of memory`：用 `-n 20000000`。

## 自检清单

- [ ] `make` 无报错；`./cudaSaxpy -n 64` 打印出合理的时间与 GB/s。
- [ ] 程序对结果做过检查（`main.cpp` 没有校验；你可以在 `saxpyCuda` 之后自己抽样比较 CPU 结果，或者按 `tutorial/vecadd.cu` 的写法验证）。
- [ ] 两组计时都有输出：整个流程 vs 仅 kernel。
- [ ] 写完了 Question 1、2，注明 GPU 型号、N、驱动/CUDA 版本。
