# CUDA 十分钟入门（配合本作业使用）

> 如果你以前没写过 CUDA，**先读这一页，再跑三个示例程序**，然后开始 Part 1。
> 本页只讲完成 Assignment 3 需要的概念；更系统的内容见文末资料。

## 1. CPU 和 GPU 的区别（心智模型）

| | CPU | GPU |
|---|---|---|
| 核心数 | 几个到几十个 | 几千个（向量单元） |
| 适合 | 复杂控制流、延迟敏感的串行代码 | 大量相同操作的**数据并行** |
| 内存 | 容量大、latency 低 | 带宽高、容量较小、延迟高 |

CUDA 程序由两部分组成：

- **host 代码**：普通的 C++，在 CPU 上运行。负责分配 GPU 内存、拷贝数据、启动 kernel。
- **device 代码**：用 `__global__` 标记的函数（叫 **kernel**），在 GPU 上运行。每个 CUDA 线程执行同一段代码，用线程编号决定自己处理哪份数据。

一次 kernel 启动的写法是：

```cpp
kernel<<<gridDim, blockDim>>>(arg0, arg1, ...);
//        多少个 block  每个 block 多少个线程
```

- 线程组织成三层：**grid → block → thread**。每个线程有自己的 `blockIdx`、`threadIdx`、`blockDim`。
- 一维情况下最常用的全局编号：`int i = blockIdx.x * blockDim.x + threadIdx.x;`。
- 硬件以 **warp**（32 个线程）为单位调度；同一 warp 的线程最好走相同的分支、访问相邻内存。
- 一个 block 里的线程可以用 `__syncthreads()` 同步，并共享一块 **shared memory**。

## 2. 最小程序：`hello.cu`

```bash
cd tutorial
make                     # 编译 hello、vecadd、race
./hello
```

`hello` 做三件事：

1. `cudaGetDeviceProperties`：打印你的 GPU 名称、compute capability（如 `12.0` → 编译目标 `sm_120`）、SM 数量、显存、shared memory 大小。
2. `printThreadIds<<<2, 4>>>()`：启动 2 个 block × 4 个线程 = 8 个线程。每个线程打印自己的编号。注意**输出顺序不确定**——线程是并发执行的。
3. `cudaDeviceSynchronize()`：等待 GPU 上所有工作完成，同时返回错误码。

> **异步是 CUDA 最容易踩的坑**：`kernel<<<...>>>()` 只是把任务放进队列就立刻返回。不调用 `cudaDeviceSynchronize()`（或之后某个会同步的 API），你既看不到 kernel 的错误，也会把计时测成“启动开销”而不是“执行时间”。

## 3. 显存管理：`vecadd.cu`

```bash
./vecadd          # 默认 16M 个 float
./vecadd 1048576  # 也可以指定元素个数
```

它演示了每次写 CUDA 程序的固定五步：

```cpp
cudaMalloc(&d_ptr, bytes);                                    // 1. 在 GPU 上分配
cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice);     // 2. 拷进去
kernel<<<blocks, threadsPerBlock>>>(d_ptr, ...);              // 3. 启动 kernel
cudaDeviceSynchronize();                                      // 4. 等它结束
cudaMemcpy(h_ptr, d_ptr, bytes, cudaMemcpyDeviceToHost);     // 5. 拷回来，然后 cudaFree
```

要点：

- host（CPU）**不能**直接读写 `d_ptr` 指向的显存，必须通过 `cudaMemcpy`。
- kernel 里必须做边界检查 `if (i < n)`，否则当 `n` 不是 block 大小的倍数时，最后的线程会越界访存。
- 示例里分别计了 **总时间**（拷贝 + kernel + 拷贝）和 **kernel 时间**。你会发现数据量小时，拷贝时间远大于计算时间。这正是 Part 1 要你观察的现象。
- 每个 CUDA API 调用都可能失败（例如显存不够）。示例用 `CUDA_CHECK` 宏检查，你写大作业时也应该这样做。kernel 的错误是异步报告的，要检查 `cudaDeviceSynchronize()` 的返回值。

## 4. 并发写同一地址：`race.cu`

```bash
./race
./race 1048576
```

`race` 用直方图演示**原子性**问题：`bins[values[i]]++` 是“读 → 加 1 → 写回”三步，多个线程同时改同一个 bin 时会互相覆盖，结果是总数严重偏少。改用 `atomicAdd(&bins[values[i]], 1)` 后结果正确。

这对应 Part 3 的渲染器：

1. **原子性**：两个圆可能同时给同一个像素混色。读取像素 → 计算颜色 → 写回像素这整段必须不可分割，否则会丢更新。
2. **顺序**：圆是半透明的，混合运算不满足交换律：

   ```text
   result = C_alpha * C_rgb + (1 - C_alpha) * P
   ```

   先画红再画蓝，和先画蓝再画红，得到的像素颜色不同。`atomicAdd` 只保证不丢，不保证顺序；所以渲染器还需要让**同一像素**按圆的输入顺序更新。

> 提示：如果让**一个线程负责一个像素**并依次遍历圆，那么同一像素只有这个线程会写——原子性和顺序都自动满足。难点在于这样太慢（每个像素都要检查所有圆），你需要设计更好的分解。Part 3 的 README 会详细讨论。

## 5. 必须记住的术语

| 术语 | 含义 |
|---|---|
| kernel | `__global__` 函数，一次启动由很多线程各自执行一遍 |
| grid / block / thread | 启动规模：block 数、每 block 线程数、线程编号 |
| warp | 32 个连续线程，硬件调度的基本单位；分支发散会让同 warp 串行执行两条路径 |
| SM | Streaming Multiprocessor，GPU 上的“核”；block 被分配到 SM 上执行 |
| global memory | 显存，所有线程可访问，带宽高但延迟高；`cudaMalloc` 分配 |
| shared memory | block 内共享的高速片上内存，`__shared__` 声明；容量有限（每 block 48 KiB 左右） |
| constant memory | `__constant__` 只读内存，适合所有线程读同一份参数（本作业的 `cuConstRendererParams`） |
| `__syncthreads()` | block 内屏障：所有线程都到达后才继续 |
| atomic | `atomicAdd` / `atomicCAS` / `atomicExch` 等，对全局或共享内存做不可分割的读-改-写 |
| coalescing | 同一 warp 访问相邻地址时，内存请求会被合并，带宽利用率高 |
| compute capability | GPU 架构版本（`sm_75`、`sm_120` 等）。编译时必须为目标架构生成代码，否则报 `no kernel image is available` |

## 6. 和本作业三部分的对应关系

| 作业 | 练什么 | 对应教程 |
|---|---|---|
| Part 1 `saxpy` | 显存分配/拷贝、kernel 启动、`cudaDeviceSynchronize` 计时 | `vecadd.cu` |
| Part 2 `scan` / `find_repeats` | 多轮 kernel 启动、线程数随每轮工作量变化、shared memory、数据重排 | `hello.cu` 的索引计算 + Part 2 README |
| Part 3 `render` | 原子性与顺序、shared memory 前缀和、分块、局部累加、性能优化 | `race.cu` + Part 3 README |

## 7. 你可能想改一改的练习（可选）

- 把 `hello.cu` 里的 `<<<2, 4>>>` 改成 `<<<1, 16>>>`，观察全局编号。
- 在 `vecadd.cu` 中删掉 `if (i < n)`，用 `./vecadd 1000` 跑一次，再用 `CUDA_CHECK(cudaDeviceSynchronize())` 看错误信息（越界访问通常会报 `an illegal memory access`）。
- 把 `race.cu` 的原子版本改成 `atomicCAS` 循环实现的 `atomicAdd`，理解“原子”是靠什么循环完成的。
- 修改 `vecadd.cu` 的 `threadsPerBlock`（64/128/256/512/1024），对比 kernel 时间。

## 8. 常见错误

- **忘记同步就计时**：kernel 时间看起来只有几微秒，实际是在测 API 调用。
- **以为 kernel 会检查边界**：越界读写不一定立刻报错，可能悄悄破坏其他数组或稍后报 `illegal memory access`。
- **在 host 上访问 device 指针**：段错误。
- **所有线程写同一个变量而不加原子操作**：偶发错误，且和线程调度有关。
- **shared memory 同步缺失**：写入后没 `__syncthreads()` 就读，结果取决于调度。
- **编译目标和 GPU 不匹配**：本仓库的 Makefile 会用 `scripts/cuda_arch.sh` 从 `nvidia-smi` 自动检测；换了机器请重新 `make clean && make`。

## 资料

- CUDA C++ Programming Guide：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- CUDA C++ Best Practices Guide：<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- Thrust 文档：<https://docs.nvidia.com/cuda/thrust/index.html>
- 原课程 FAQ / 提示：见根目录 README 的「资料」。
