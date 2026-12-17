# Part 2：CUDA 热身 2 —— 并行前缀和与 `find_repeats`（10 分）

> 根目录 [README](../README.md) 有环境搭建和远程 legion 工作流。先读 [tutorial/README.md](../tutorial/README.md)，并跑过 `tutorial/hello`。

## 任务

实现两件事：

1. `exclusive_scan`：对 GPU 全局内存中的整数数组做**独占前缀和**（exclusive prefix sum）。
2. `find_repeats`：给定整数数组 `A`，返回所有满足 `A[i] == A[i+1]` 的下标 `i`，并返回找到的个数。

例子：

```text
A      = {1, 2, 2, 1, 1, 1, 3, 5, 3, 3}
输出   = {1, 3, 4, 8}        （4 个）
```

另外：`./cudaScan -t` 会用 Thrust 的实现；**做出和 Thrust 有竞争力的实现可加最多 2 分**（可选）。

## 独占前缀和

输入 `A`，输出 `output[i] = A[0] + A[1] + ... + A[i-1]`（不含 `A[i]`）：

```text
A      = {1, 4, 6, 8, 2}
output = {0, 1, 5, 11, 19}
```

原课程的描述（同样是课程数据的算法）：

```c
void exclusive_scan_iterative(int* start, int* end, int* output) {
    int N = end - start;
    memmove(output, start, N*sizeof(int));

    // upsweep（上扫）阶段
    for (int two_d = 1; two_d <= N/2; two_d*=2) {
        int two_dplus1 = 2*two_d;
        parallel_for (int i = 0; i < N; i += two_dplus1) {
            output[i+two_dplus1-1] += output[i+two_d-1];
        }
    }
    output[N-1] = 0;

    // downsweep（下扫）阶段
    for (int two_d = N/2; two_d >= 1; two_d /= 2) {
        int two_dplus1 = 2*two_d;
        parallel_for (int i = 0; i < N; i += two_dplus1) {
            int t = output[i+two_d-1];
            output[i+two_d-1] = output[i+two_dplus1-1];
            output[i+two_dplus1-1] += t;
        }
    }
}
```

这里 `parallel_for` 表示循环体可以并行执行；两个外层的 `for (two_d ...)` 循环之间是串行的。你要把它翻译成 CUDA：

- 每轮 `two_d` 对应一次 kernel 启动；**内层**循环的每次迭代对应一个线程。
- 每轮启动的线程数是 `N_rounded / (2 * two_d)`（`N_rounded` 见下），而不是固定的 N。原题特别提醒：如果图省事每次启动 N 个线程再用 `if` 过滤，最后一轮只有 2 个线程干活，性能会很差。
- 每轮计算互不重叠（同一轮的每个线程写不同的位置），所以轮与轮之间不需要显式同步；同一 CUDA stream 上的 kernel 按顺序执行。
- 下扫阶段每个线程读 `output[i+two_d-1]` 和 `output[i+two_dplus1-1]`，再写回这两个位置，不同线程的下标不重叠。

### 关于长度不是 2 的幂

`cudaScan()` 会把数组长度向上取整到 2 的幂 `N_rounded` 再分配 GPU 缓冲区，但**只把前 N 个元素**从 CPU 拷进去，`[N, N_rounded)` 里的内容未初始化，并且只检查前 N 个输出。所以：

- 你的 `exclusive_scan(input, N, result)` 里可以自己算 `N_rounded = nextPow2(N)`（`scan.cu` 开头已有这个函数），并只处理到 `N_rounded`。
- 尾部垃圾只影响下标 ≥ N 的输出；对下标 < N 的独占前缀和，它只依赖输入下标 < i 的元素，所以不受影响。
- `cudaScan()` 把输入同时拷进了 `device_input` 和 `device_result`，所以你可以做原地扫描（以 `result` 为工作数组）。但 `find_repeats` 调用 `exclusive_scan` 时要自己注意别把还要用的数组覆盖掉。

## 代码导览

| 文件 | 作用 |
|---|---|
| `scan.cu` | `exclusive_scan()` 和 `find_repeats()` 的 TODO，kernel 也写在这里；`cudaScan()` / `cudaScanThrust()` 是计时包装，不要改 |
| `main.cpp` | 生成输入（`-i random` 或 `-i ones`）、调用、和 CPU 参考实现比对并打印 `Student GPU time` |
| `checker.py` | 对 1M / 10M / 20M / 40M 元素测试正确性并和 `cudaScan_ref_x86` 比时间 |
| `cudaScan_ref_x86` | 预编译的参考实现（x86-64），用来在同一台机器上算 T_ref |

## 构建与验证

```bash
cd scan
make
./cudaScan -m scan -i ones -n 64            # 期望输出 0 1 2 ... 63
./cudaScan -m scan -i random -n 1024
./cudaScan -m find_repeats -i ones -n 64    # 期望 0 1 2 ... 62
./cudaScan -m find_repeats -i random -n 1024
./cudaScan -m scan -t -n 1000000            # Thrust 版本，作为性能对照
```

> 注意：`-i ones` 的数组全是 1，`find_repeats` 应输出 `0,1,...,length-2`，共 `length-1` 个；`scan` 应输出 `0,1,2,...`。这两个确定性输入很适合调试。
> 默认 `-n` 是 64；`-i` 默认 `random`（随机数种子是 `time(NULL)`，每次运行不同）。

正确性通过后跑性能表：

```bash
python3 checker.py scan
python3 checker.py find_repeats
```

它会把 4 个规模的结果按原作业格式打印成表格，并与同目录的参考程序比较。**只有正确才会比较时间**；满分要求你的时间在参考实现的 20% 以内（`T <= 1.20 * T_ref`），这与原作业一致。

## 一步步实现 `exclusive_scan`

1. 在 `scan.cu` 顶部写两个小 kernel（名字随意），对应上扫与下扫：

   ```cpp
   __global__ void upsweep_kernel(int* data, int N_rounded, int two_d) {
       int idx = blockIdx.x * blockDim.x + threadIdx.x;
       int i = idx * (2 * two_d);
       if (i + 2 * two_d - 1 < N_rounded)   // 实际上线程数刚好，不会越界
           data[i + 2 * two_d - 1] += data[i + two_d - 1];
   }

   __global__ void downsweep_kernel(int* data, int N_rounded, int two_d) {
       int idx = blockIdx.x * blockDim.x + threadIdx.x;
       int i = idx * (2 * two_d);
       if (i + 2 * two_d - 1 < N_rounded) {
           int t = data[i + two_d - 1];
           data[i + two_d - 1] = data[i + 2 * two_d - 1];
           data[i + 2 * two_d - 1] += t;
       }
   }
   ```

2. 在 `exclusive_scan()` 里计算 `N_rounded = nextPow2(N)`，然后：

   ```cpp
   for (int two_d = 1; two_d <= N_rounded / 2; two_d *= 2) {
       int work = N_rounded / (2 * two_d);       // 本轮需要多少个线程
       int blocks = (work + 255) / 256;
       upsweep_kernel<<<blocks, 256>>>(result, N_rounded, two_d);
   }
   // 把最后一个元素清零：可以直接写 kernel，或 cudaMemset 某个 4 字节位置
   //   （注意 output[N_rounded - 1] 的下标，不是 N-1）
   cudaMemset(result + (N_rounded - 1), 0, sizeof(int));   // 可行，因为 0 的字节全 0
   for (int two_d = N_rounded / 2; two_d >= 1; two_d /= 2) {
       int work = N_rounded / (2 * two_d);
       int blocks = (work + 255) / 256;
       downsweep_kernel<<<blocks, 256>>>(result, N_rounded, two_d);
   }
   ```

   `work` 可能小于 256，`blocks = 1` 也没问题；kernel 里的越界 `if` 是保险。也可以不加 `if`，因为 `work` 保证正好覆盖 `N_rounded`。`cudaMemset` 清 4 字节为 0 在整数上就是 0，这是个小技巧；或者写一个小 kernel 更直观。

3. `N = 1` 的边界：`two_d = 1 <= 0` 为假，直接 `result[0] = 0`。可以自己验证。

4. 验证：`./cudaScan -m scan -i ones -n 64 -t` 与你自己的输出对上，再用 `-i random` 和大小如 1000（不是 2 的幂）检查。

> 原题说这题“主要是练习写 CUDA 和数据并行思维，而不是调性能”。直接按伪代码移植通常就能拿满分。如果比参考慢，先看是不是每轮都启动了 N 个线程（见前面的提醒），或者 kernel 里做了多余的分支。

## 实现 `find_repeats`

思路（这就是前缀和在这里的用途）：

1. 定义一个 **flag 数组** `flag[i] = (i < length - 1 && input[i] == input[i+1]) ? 1 : 0`。`flag` 的每个 1 对应一个要输出的下标。
2. 对 `flag` 做 `exclusive_scan`，得到 `pos[i]` = **第一个在 i 之前的 1 应该写到哪里**。若 `flag[i] == 1`，则 `i` 应写入 `output[pos[i]]`；`flag[i] == 0` 的位置不写。
3. 用一个 kernel 把所有 `block` 为 1 的下标 scatter 到 `output[pos[i]]`。
4. 返回 `flag` 中 1 的总数：等于 `pos[length_rounded - 1] + flag[length_rounded - 1]`，或者分配一个 device 计数器在 scatter kernel 里 `atomicAdd`，或者把 `pos[length_rounded - 1]` 拷回 host 读出来。注意 `flag` 在 `[length-1, length_rounded)` 上都必须是 0（用 `cudaMemset` 先把整个 flag 缓冲区清零最省心）。

注意几个细节：

- `find_repeats` 收到的是 **device 指针**（`device_input`、`device_output`，都在 GPU 显存里），函数本身运行在 CPU 上；你需要 `cudaMalloc` 临时缓冲区并自己 `cudaFree`。
- 数组长度是 `length`，但缓冲区按 `length_rounded = nextPow2(length)` 分配。`flag` 和 `pos` 也按 `length_rounded` 分配。
- `input[length-1]` 没有 `input[length]` 可比较，不要把越界内存读进来当比较对象。
- 调用 `exclusive_scan(flag, length_rounded, pos)` 或者 `exclusive_scan(flag, length, pos)` 都可以（内部都会向上取整），只要 `pos` 缓冲区足够大。
- 计时包装 `cudaFindRepeats()` 会 `cudaDeviceSynchronize()` 后再测，你的函数里不需要自己同步；但 kernel 之间的顺序由同一 stream 保证。

## 常见错误

- 用 `N` 而不是 `nextPow2(N)` 来算轮数和 `output[N-1] = 0`。当 N 不是 2 的幂时，`cudaScan` 分配的是向上取整的长度，算法必须按 2 的幂执行。
- 下扫阶段把两个 `output[...]` 的读写顺序写错（先把 `t` 存下来，再覆盖左边，再加到右边）。
- 每轮启动 N 个线程再用 `if (idx < work)` 过滤 → 正确但慢，可能在 checker 里拿不到性能分。
- `find_repeats` 里直接访问 `device_input[i]` 的 host 代码 → 段错误（device 指针不能在 CPU 上解引用）。
- `find_repeats` 忘记把 `[length-1, length_rounded)` 的 flag 清零 → 尾部垃圾可能变成额外的重复项。
- 用 `exclusive_scan` 时把 `flag` 当成原地数组，结果后面 scatter 时读到的 `flag` 已经被改掉。
- 返回的计数用 `int` 出错（例如返回了 `pos[length-1]` 而不是最后一个 1 之后的位置）：用小例子手算一遍核对。
- 对 `cudaScan_ref_x86` 跑 checker 时报 `libcudart.so.12: cannot open shared object file` → 你没 `source scripts/env.sh`，或 conda 环境没装好。

## 自检清单

- [ ] `ones` 和 `random`、`scan` 和 `find_repeats` 四种组合、多个 N（含非 2 的幂，如 1000）都通过。
- [ ] `./cudaScan -m scan -i ones -n 64` 输出 `0,1,2,...` 风格的结果并且 `Scan outputs are correct!`。
- [ ] `checker.py scan` 和 `checker.py find_repeats` 都打印了分数表。
- [ ] （选做）`-t` 的 Thrust 时间与你的时间做过对比，你能解释差距来源。
- [ ] 报告中注明跑在 legion 还是本机、N、GPU 型号。
