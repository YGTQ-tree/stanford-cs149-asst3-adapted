# Assignment 3：用 CUDA 写一个简单的并行圆渲染器（本地 / legion RTX 5060 版）

本作业改编自 Stanford CS149 Assignment 3（<https://github.com/stanford-cs149/asst3>）。原作业要求在 Stanford 的 myth 机器和 AWS 的 T4 GPU 云主机上完成跑分；这里把它改写成可以在**本机（Intel i5-11300H + NVIDIA MX450 2 GB）**或**远端 `ssh legion`（Core Ultra 9 275HX + RTX 5060 Laptop 8 GB，WSL2）**上直接完成的版本，保留原作业的全部核心内容：

1. 写 CUDA 程序的基本流程：显存分配、主机↔设备拷贝、kernel 启动、异步执行与同步计时（Part 1 `saxpy`）。
2. 用多轮 kernel 启动实现并行前缀和（scan），并在此基础上实现 `find_repeats`（Part 2）。
3. 设计并实现一个**正确且快速**的并行圆渲染器：满足**原子性**和**顺序**两个不变量，并针对 8 个场景优化性能（Part 3，主体）。
4. 测量、分析并用数据解释你的设计取舍（实验报告）。

| 阶段 | 分值 | 内容 | 入口 |
|---|---|---|---|
| Part 1 · 5 分 | CUDA 热身：SAXPY + 两种计时 | 补全 `saxpyCuda()`，回答问题 1、2 | [saxpy/README.md](saxpy/README.md) |
| Part 2 · 10 分 | CUDA 热身：并行前缀和与 `find_repeats` | 实现 `exclusive_scan`、`find_repeats` | [scan/README.md](scan/README.md) |
| Part 3 · 72 分实现 + 13 分报告 | 并行圆渲染器 | 修好并优化 `cudaRenderer.cu`，跑 `checker.py` | [render/README.md](render/README.md) |
| 加分 · 最多 10 分 | 更高性能 / CPU 并行渲染器；Part 2 Thrust 最多 2 分 | 见各分题说明 | — |
| 入门 · 不计分 | CUDA 十分钟入门 + 三个可运行示例 | 先读，再开始 Part 1 | [tutorial/README.md](tutorial/README.md) |

合计 100 分（5 + 10 + 72 + 13），另有加分项。没有 Gradescope、云端跑分或课程截止日期；把 `writeup.pdf`（或 `writeup.md`）和代码放在仓库里提交即可。

## 支持的机器

| | 本机（`ygtqtree-Yoga`） | `ssh legion` 远端 |
|---|---|---|
| CPU | i5-11300H，4 核 / 8 线程（超线程） | Core Ultra 9 275HX，24 逻辑核（WSL2 下 `T=24`） |
| GPU | NVIDIA GeForce MX450，2 GB，compute capability **7.5**（`sm_75`） | NVIDIA GeForce RTX 5060 Laptop，8 GB，compute capability **12.0**（`sm_120`） |
| 驱动 / CUDA 运行时 | 驱动 595.99.02，CUDA 13.2 | WSL 驱动 616.56，CUDA UMD 13.4 |
| 本仓库使用的编译器 | mamba 环境 `cuda` 中的 CUDA **12.9**（`nvcc 12.9.86`） | 同左 |
| 显示 | 有 freeglut，`-i` 交互可用 | WSL2 无头（除非装了 freeglut，否则自动编译无窗口版） |

- Compute capability **12.0（Blackwell）** 需要 CUDA **12.8 或更新**才能生成 `sm_120` 代码；`sm_75` 需要 CUDA 仍支持 Turing 的版本。**CUDA 12.9 同时支持两者**，所以两台机器用同一个 mamba 环境配方。
- 两台机器都没有系统级 `nvcc`，也不需要 root：用 mamba 在 `~/miniforge3/envs/cuda` 安装工具链即可（见下）。
- 本作业建议用 **legion** 做主要开发和跑分：显存 8 GB（`rand1M`/`micro2M` 的临时缓冲更宽裕）、GPU 更快，且不会占用本机桌面。但**任何一台都能完成全部必做项**；本机 2 GB 显存做 Part 3 时要留意临时分配的大小。
- Makefile 会调用 `scripts/cuda_arch.sh` 从 `nvidia-smi` 自动检测目标架构，生成 `-gencode arch=compute_XX,code=sm_XX`。**换机器后请 `make clean && make`**，不要直接拷贝另一台机器的可执行文件/obj。
- 双机报告：可以在两台机器上分别测，但绝对时间不能跨机器比较；只比较同一台机器上的 `T_ref` 和你的时间，或各自的加速比。报告里写明每张表是哪台机器的。

## 环境搭建（mamba 管理 CUDA）

所有命令都在 `asst3/` 根目录（本机）或远端快照目录中运行。只需要 **Linux / WSL2、g++、GNU Make、Python 3、一个有 NVIDIA 驱动的 GPU、一个 mamba/miniforge**。不需要 ISPC、Eigen2、AWS 账号或 Stanford 环境。

```bash
./scripts/install_cuda.sh      # 用 mamba 创建名为 cuda 的环境，装 CUDA 12.9 的 nvcc+cudart+CCCL/Thrust
source ./scripts/env.sh        # 把 nvcc 和 libcudart 放进当前 shell 的 PATH / LD_LIBRARY_PATH
./scripts/machine_info.sh      # 打印 CPU/GPU/驱动/nvcc/工具链，写报告时要用
```

- `install_cuda.sh` 也可以收环境变量：`CUDA_VERSION=12.9 CUDA_ENV=cuda ./scripts/install_cuda.sh`。如果本机 mamba 缓存报错，先 `mamba clean -a`，或用脚本提示的显式 channel 命令。
- 不用每次都 `mamba activate cuda`：`source ./scripts/env.sh` 会找到 `~/miniforge3/envs/cuda/bin/nvcc` 并导出 `CUDA_HOME`、`PATH`、`LD_LIBRARY_PATH`。**每个新开的 shell（包括 `ssh legion` 之后）都要重新 source 一次。**
- 首次运行可以先跑教程，确认 GPU 可用：

```bash
make -C tutorial            # 需要已 source ./scripts/env.sh
./tutorial/hello            # 打印 GPU 信息并启动 8 个线程
./tutorial/vecadd 1048576   # 演示显存拷贝、计时和结果验证
./tutorial/race 1048576     # 演示原子性与数据竞争（对应 Part 3）
```

- 三个子目录各自 `make`：

```bash
make -C saxpy -j
make -C scan  -j
make -C render -j
```

- **无窗口（headless）构建**：`render` 的 `-i` 需要 freeglut 头文件。Makefile 会自动检测：没有时编译 `display_stub.cpp`，此时 `-r cpuref`、`-r cuda`、`-c`、`-b`、`-f` 都正常，只是 `-i` 打印提示后退出。若之后装了 `freeglut3-dev`，重新 `make clean && make`（或 `make USE_GL=1`）即可。
- 如果某些命令报 `CUDA toolkit not found`：先 `source ./scripts/env.sh`；也可以 `export CUDA_HOME=/path/to/cuda` 或 `CUDA_ARCH=120 make ...` 手动指定。

## 从这里开始（5 分钟冒烟测试）

先确认起始代码能编译、CPU 参考渲染器能出图（**起始代码在 Part 1/2/3 都故意是不完整或错误的**，这些失败是预期的，不是环境问题）：

```bash
source ./scripts/env.sh
make -C saxpy && make -C scan && make -C render
./saxpy/cudaSaxpy -n 64                    # 起始代码 TODO 未填，可能报错/结果不对
./scan/cudaScan -m scan -i ones -n 64      # 起始代码未实现，会失败
cd render
./render -r cpuref rgb -s 256 -f /tmp/rgb_cpu   # 应输出 /tmp/rgb_cpu_0000.ppm
./render -c rgb -s 256 -S 1 -f /tmp/rgb_check   # 应看到 Mismatch detected（预期！）
```

需要复习 CUDA 基本概念时先读 [tutorial/README.md](tutorial/README.md) 并跑上面的三个示例。

## 在远程主机 `legion` 上工作

`legion` 是 24 逻辑核 + RTX 5060 8 GB 的 WSL2 机器，通过 `ssh legion` 访问。推荐流程：

1. 在**本机**仓库根目录运行同步脚本（需要 `ssh legion` 可登录、本地和远端有 `rsync`）：

   ```bash
   ./scripts/check_legion.sh
   ```

   它做四件事：把当前源码/脚本/文档复制到远端一个**新的** `/tmp/asst3.XXXXXXXX` 快照（不复制 `.git`、`objs/`、本地二进制、日志和 PPM，不覆盖之前快照）；若远端没有 `cuda` 环境会先运行 `scripts/install_cuda.sh`；打印 `machine_info.sh`；编译四个目录并运行教程示例和 CPU 参考冒烟测试。脚本最后会打印远端快照路径，**记下来**。

2. 登录并在快照目录中工作：

   ```bash
   ssh legion
   cd /tmp/asst3.XXXXXXXX
   source ./scripts/env.sh
   cd render
   make -j
   ./render -c rgb -s 256 -f /tmp/check
   ```

3. 在本机改完代码后，重新运行 `./scripts/check_legion.sh` 会生成新快照；旧快照仍在，可用于对比。`/tmp` 不适合存唯一一份源码或结果——**真正的仓库以本机为准**。如果你直接在远端改了代码并想保留，先把改动 `rsync` 回本机仓库再提交：

   ```bash
   # 在本机执行（示例）
   rsync -av legion:/tmp/asst3.XXXXXXXX/render/ render/ --exclude objs --exclude render --exclude logs
   ```

   然后在本地检查 `git diff` 再提交。

4. 从远端取回结果/图片：

   ```bash
   scp legion:/tmp/asst3.XXXXXXXX/render/output_0000.ppm .
   ```

远端 shell 里求 `$(nproc)` 或看 GPU 用 `./scripts/machine_info.sh`；不要把本机的噪数据（例如本机的 `CUDA_ARCH=75`）带到远端。两边的 Makefile 都会自动检测 GPU 架构。

> 提交前建议把最终代码和 `writeup` 以本机仓库为准，确认 `git status` 干净、远端跑过的 `checker.py` 输出已粘贴进报告。

## 建议的完成顺序

每一步以“小测试通过 + 能看到计时输出”为完成标志，不要一次改完再调试：

1. **教程**（约 30 分钟）：读 [tutorial/README.md](tutorial/README.md)，跑 `hello`、`vecadd`、`race`。
2. **Part 1 SAXPY**（约 30–60 分钟）：补全 `saxpy.cu`，按 [saxpy/README.md](saxpy/README.md) 的步骤加计时、验证、回答问题 1、2。
3. **Part 2 scan / find_repeats**（约 1–2 小时）：按 [scan/README.md](scan/README.md) 先做 `exclusive_scan`，用 `-i ones` 验证，再做 `find_repeats`，最后跑 `checker.py scan` 和 `checker.py find_repeats`。
4. **Part 3 正确性**（约 2–4 小时）：按 [render/README.md](render/README.md) 做“像素并行基线” → 选择一个 tile/分桶方向 → 用 `./render -c` 在小场景上验证正确性。**先求对，再求快。**
5. **Part 3 性能**（约 2–5 小时或更多）：跑 `checker.py --runs 1 <scene>` 做快速迭代，记录参数扫描（tile 大小、block 大小、每线程像素数），再跑完整 `checker.py`。
6. **整理报告和提交**：粘贴分数表、机器信息、设计说明、测量数据，运行 `create_submission.sh`。

## 怎么测性能

1. **先排错再计时**：用小尺寸和 `-c` 确认正确；再在目标机器上跑计时。计时时关闭其他负载（浏览器、下载、其他 CUDA 任务），笔记本接通电源并使用性能模式；`nvidia-smi` 记下 GPU 型号、驱动、功耗/温度状态。WSL2 下看不到 CPU 频率和温控细节，记录这一点即可。
2. **固定计时方式**：
   - Part 1：`./cudaSaxpy -n 20000000`（或 100M，写明 N），看程序打印的两组时间（你加的 kernel-only 和程序自带的整体时间）。
   - Part 2：`python3 checker.py scan` 和 `python3 checker.py find_repeats`；默认 4 个规模 × 若干次，程序取最小值。
   - Part 3：`python3 checker.py`（完整 8 场景 × 3 次取最小）或 `python3 checker.py --runs 1 rand10k`（开发时快速反馈）。计时的命令等价于 `./render -r cuda -b 0:4 <scene> -s 1024 -f logs/output`，读的是 `Total:` 行。
3. **和同一台机器上的参考实现比**：Part 2 是 `cudaScan_ref_x86`，Part 3 是 `render_ref_x86`（x86-64 机器；本机和 legion 都是 x86-64，所以都用 `*_x86`）。参考程序需要 `libcudart.so.12`，**先 `source ./scripts/env.sh`** 再运行 checker。
4. **区分两个量**：你的时间相对参考时间的比值（`T / T_ref`，越小越好，决定性能分）以及你的实现相对 CPU 参考的加速比（`T_cpu_ref / T`，衡量并行度）。不同机器比绝对时间没有意义。
5. **多次运行**：GPU 笔记本会有温度/功耗波动，WSL2 也可能和 Windows 桌面共享 GPU。报告里给出多次测量（checker 默认取 3 次最小值），不要只取一次异常值。
6. **正确性优先**：`checker.py` 先跑 `-c` 再计时；错误场景直接记 0 分。改了优化后每次都要确认 `-c` 仍然通过。

## 怎么写实验报告

工程目标是把正确、快速的实现交出来；报告的目标是**用数据讲清楚你的设计选择和取舍**。建议按下面的骨架（`writeup.md` 或 `writeup.pdf`，约 3–6 页即可）：

1. **机器与环境**：贴 `./scripts/machine_info.sh` 的输出（每台用到的机器各一份），写明 `T`、GPU 型号/显存/compute capability、CUDA 版本、你在哪台机器上跑分。
2. **Part 1**：两组计时的数值，Question 1、2 的回答（含带宽计算：用了哪些字节数、标称带宽从哪里查的、为什么整体带宽低于 GPU 显存带宽）。
3. **Part 2**：`exclusive_scan` 的 kernel 结构（每轮多少线程、为什么）；`find_repeats` 的 flag/scan/scatter 设计；两个 checker 表和与 Thrust 的对比（如果做了）。
4. **Part 3 正确性设计**：如何分解（像素并行 / tile / 分桶）；圆如何分配到 block/线程；**原子性和顺序分别由什么保证**；同步点在哪里（`__syncthreads`、kernel 边界、原子操作）；有没有用 `exclusiveScan.cu_inl` / `circleBoxTest.cu_inl`。
5. **Part 3 性能数据**：完整的 `checker.py` 分数表；记录你试过的 tile 大小/block 大小/线程映射与对应的 `Rand 10k`、`rand100k`、`rand1M` 时间；哪些场景离 `T_ref` 最远、为什么（圆的大小分布/数量、tile 数量、内存占用、内存带宽、开销量）。一张“配置 × 时间”的小表比大段文字有用。
6. **失败或放弃的方案**：例如“先试了 per-pixel 锁，发现 deadlock/太慢；试了 atomicAdd 分桶但顺序不对，因为……”。这部分是评分很看重的分析能力证据。
7. **自我评价**：哪里还不够快、如果继续做会怎么改；有没有做加分项。

写报告时的格式要求：分数表原样粘贴（或整理成 Markdown 表格），注明机器和运行参数（`-s 1024`、`-b 0:4`、checker 的 `--runs`）；不要伪造数据，`checker.py` 会重新运行验证你的分数与报告一致。

## 交付与自评

- **代码**：`saxpy/saxpy.cu`、`scan/scan.cu`、`render/cudaRenderer.cu`（可以在 `render/` 中新增 `.cu/.cpp/.h` 辅助文件，但不要改 `benchmark.cu`、`checker.py` 的评分逻辑，也保持 `render/cudaRenderer.h` 与 `circleRenderer.h` 的接口兼容）。`tutorial/`、`scripts/`、`common/cuda.mk` 是环境辅助文件，不需要改动（除了报告可能引用它们）。
- **报告**：`writeup.pdf` 或 `writeup.md`，包含上述内容。原作业的截止日期和 Gradescope 提交要求不适用；如果课程另有要求以课程通知为准。
- **打包**：原起始代码的 `create_submission.sh` 会 `make clean` 后打包 `saxpy scan render`（现在会跳过 `objs`、日志和输出图片，并包含 `common` 和 `scripts` 辅助文件以便复现环境）。运行：

  ```bash
  sh create_submission.sh      # 生成 asst3.tar.gz
  ```

  注意它会清理编译产物，打包后再跑代码需要重新 `make`。
- **自评分数**（按原作业规则）：Part 1（5 分，按问题回答完整性）、Part 2（10 分，checker 正确性 + 性能；Thrust 额外最多 2 分）、Part 3 实现（72 分 = 8 场景 ×（2 正确性 + 7 性能））、报告（13 分）。正确性全部通过但性能未达标也能拿到每个场景的正确性分。
- 所有代码必须能在目标机器上直接重新编译运行（`make clean && make`）；不要在代码中针对场景名、机器或 checker 硬编码结果。

## 捕获 CUDA 错误

默认情况下，CUDA 错误（越界访问、分配失败等）不会自动打印，而是返回错误码；不检查的话程序可能静默失败或给你错误结果。建议在 `cudaRenderer.cu` 等文件顶部加入以下宏（原作业提供，可按需修改），并用它包住所有 CUDA API 调用：

```cpp
#define DEBUG

#ifdef DEBUG
#define cudaCheckError(ans) { cudaAssert((ans), __FILE__, __LINE__); }
inline void cudaAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr, "CUDA Error: %s at %s:%d\n",
        cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}
#else
#define cudaCheckError(ans) ans
#endif
```

```cpp
cudaCheckError( cudaMalloc(&a, size*sizeof(int)) );
```

注意：

- kernel 启动本身不能直接包：错误会在下一次被包的 CUDA 调用时报告：

  ```cpp
  kernel<<<1,1>>>(a);                    // 假设这个 kernel 出错了
  cudaCheckError( cudaDeviceSynchronize() );  // 错误在这里打印
  ```

- 一旦某个 CUDA 调用报错而未被捕获，错误会“粘”在上下文里并出现在之后**任何**一次检查中。所以调试时建议包住所有你写的 CUDA API 调用；确定正确后可以在发布版本去掉 `DEBUG` 减少开销（但在报告里说明）。

（Credit: 改编自 [Stack Overflow 的经典回答](https://stackoverflow.com/questions/14038589/what-is-the-canonical-way-to-check-for-errors-using-the-cuda-runtime-api)）

## 常见错误（总表）

- 新开 shell 没 `source ./scripts/env.sh` → 找不到 `nvcc` / `libcudart.so.12`（特别是 `checker.py` 调参考程序时）。
- 在一台机器上编译的二进制复制到另一台机器跑 → `no kernel image is available for execution on the device`（架构不匹配）。每台机器重新 `make clean && make`。
- 忘记 `cudaDeviceSynchronize()` 就计 kernel 时间 → 时间几乎为 0；或忘记检查异步错误。
- 以为 `cudaDeviceSynchronize()` 一定要放在 `cudaMemcpy` 之后 → `cudaMemcpy` 默认是同步的，不需要。
- 在 host 代码里解引用 device 指针（`cudaMalloc` 返回的指针）→ 段错误。
- 所有线程写同一像素/数组元素但不用原子操作 → 偶发错误、性能正常但结果随机。
- 只保证原子性不保证顺序（或反之）→ Part 3 的 `-c` 随机报错。
- `__syncthreads()` 放在分支里 → 死锁或未定义行为。
- `exclusiveScan.cu_inl` 的线程数/长度不满足要求、线程线性下标不是 warp 顺序 → 结果错乱。
- 显存用爆但不检查 `cudaMalloc` 返回（本机 2 GB 尤其容易）→ 后面 kernel 报错或输出错。
- 用 `-s` 不是 256 倍数的尺寸做评分测试；或在远端用 `-i` 交互模式。
- 只看一次计时就下结论；或用本机/远端绝对时间互相比较。
- 报告中缺少机器信息或分数表；忘记写清楚 tile/block 参数和测试条件。

更多分题常见错误见 [saxpy/README.md](saxpy/README.md)、[scan/README.md](scan/README.md)、[render/README.md](render/README.md) 末尾，以及 [tutorial/README.md](tutorial/README.md) 的常见错误。

## 资料

- CUDA C++ Programming Guide（PDF 与网页版）：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- CUDA C++ Best Practices Guide：<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- Thrust 文档：<https://docs.nvidia.com/cuda/thrust/index.html>
- NVIDIA 开发者博客 "An Even Easier Introduction to CUDA"：<https://developer.nvidia.com/blog/even-easier-introduction-cuda/>
- C++ 常见问题（`virtual`、引用、模板等）：<https://isocpp.org/faq>
- 原作业仓库与讲义：<https://github.com/stanford-cs149/asst3>
- 本仓库 `tutorial/` 下的示例与说明；`cloud_readme.md` 是原课程 AWS 云环境的存档，**不是**本改编版的步骤。
- 需按时查阅 GPU 规格（显存带宽、SM 数）时，优先用 `nvidia-smi`/`./scripts/machine_info.sh` 与 NVIDIA 官方规格页；本机的 MX450 和远端的 RTX 5060 Laptop 的标称带宽不同，报告中要写清来源。

## 致谢

本作业改编自 Stanford CS149（Parallel Computing）Assignment 3，起始代码、参考渲染器、检查脚本和数据均来自原课程仓库 <https://github.com/stanford-cs149/asst3>。原作业的 `cloud_readme.md` 与 `handout/` 中的 AWS 截图作为存档保留；环境搭建部分按本仓库的 mamba 工作流和 `ssh legion` 远端环境改写。Mandelbrot/渲染器相关示例的原始版权声明保留在对应源文件中。
