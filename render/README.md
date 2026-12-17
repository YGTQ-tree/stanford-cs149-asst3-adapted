# Part 3：一个简单的并行圆渲染器（72 分实现 + 13 分报告）

> 这是本作业的主体，也是原课程里公认较难的一题。**建议在 Part 1、Part 2 都通过之后再来做**，并且留出足够时间。根目录 [README](../README.md) 有环境搭建和远程 legion 工作流；先读 [tutorial/README.md](../tutorial/README.md)。

## 文件结构

`render/` 目录下你需要关心的文件：

| 文件 | 作用 |
|---|---|
| `main.cpp` | 解析参数、加载场景、调用 `startBenchmark` 或 `CheckBenchmark` |
| `refRenderer.cpp/.h` | **串行 CPU 参考实现**，画面结果以它为准；你不需要改 |
| `cudaRenderer.cu/.h` | **你要修改的 CUDA 实现**（目前是错误版本）以及所有 GPU kernel |
| `circleRenderer.h` | 渲染器接口和 `SceneName` 枚举 |
| `sceneLoader.cpp/.h` | 生成/加载各种场景的圆数据（位置、速度、颜色、半径） |
| `benchmark.cu` | 计时和 `--check` 图像比较的逻辑；不要改 |
| `circleBoxTest.cu_inl` | 提供的“圆是否与矩形相交”设备函数，优化时会用到 |
| `exclusiveScan.cu_inl` | 提供的 shared memory 独占前缀和实现，可能会用到 |
| `lookupColor.cu_inl` / `noiseCuda.cu_inl` | 雪景的颜色表和噪声，不需要改 |
| `checker.py` | 自动测试 8 个评分场景的正确性与性能 |
| `render_ref_x86` | 预编译的参考 CUDA 实现（用于算 T_ref） |

## 构建与第一次运行

```bash
cd render
make                       # 自动检测 GPU 架构；没有 freeglut 头文件时自动编成无窗口版
./render -r cpuref rgb     # CPU 参考渲染器，输出 output_0000.ppm（3 个圆）
./render -r cuda   rgb     # 起始 CUDA 实现（错误的）
./render -r cpuref snow    # 雪景（多帧；默认只渲染第 0 帧）
```

- 输出文件默认是 `output_XXXX.ppm`，用 `-f name` 改前缀。
- `-s N` 指定图像边长（默认 1024，即 1024×1024）；**评分只测试 256 的倍数的边长**。
- `-b START:END` 渲染第 `[START, END)` 帧并打印平均时间。例如 `-b 0:4`。
- `-r cpuref` 用 CPU 参考实现，`-r cuda` 用你的实现（默认就是 cuda）。
- `-c` 做正确性检查：同时跑 CPU 参考和 CUDA，逐像素比较（容差 0.1，忽略 alpha）。例如：

  ```bash
  ./render -c rgb -s 256 -f /tmp/check      # 快速检查一个场景
  ./render -c rand10k -s 512 -f /tmp/check  # 稍大
  ```

- 查看 PPM：可以在本地 `scp legion:/path/output_0000.ppm .` 后用支持 PPM 的看图软件打开（Linux 的 Eye of GNOME、ImageMagick `display`、GIMP 都可以）；也可以转成 PNG：

  ```bash
  python3 -c "from PIL import Image; Image.open('output_0000.ppm').save('output.png')"
  ```

  （需要 Pillow；没有的话 `python3 -m pip install pillow` 或直接拷贝 PPM 用看图软件打开。）
- `-i` 是交互窗口（需要 X11/freeglut）。在 `ssh legion` 或无头环境里不用它：本仓库的 Makefile 在没有 freeglut 头文件时会编译 `display_stub.cpp`，此时 `-i` 会打印提示并退出，其他功能不受影响。想交互的话需要 X11 转发或本地有显示器的机器（本机有 freeglut 时 `make` 自动启用）。

## 理解参考实现：圆渲染在做什么

先读 `refRenderer.cpp` 的 `RefRenderer::setup()`、`loadScene()`、`clearImage()`、`render()`、`advanceAnimation()`。

每个圆有 3D 位置 `(x, y, z)`、速度、半径和 RGB 颜色。注意这里的坐标系：`x, y ∈ [0,1]` 是屏幕归一化坐标，`z` 是深度（只用于雪景的明暗）。渲染一帧的串行算法：

```text
清空图像
对每个圆（按输入顺序）：
    计算它投影到屏幕上的包围盒
    对包围盒内的每个像素：
        取像素中心点 (归一化坐标)
        如果中心点在圆内：
            计算该圆对这个像素的颜色贡献
            把它混合到图像的这个像素上
```

“像素中心是否在圆内”的判定和“混合”的公式是：

```text
dist² = (p.x - pixel.x)² + (p.y - pixel.y)²
圆覆盖像素 ⇔ dist² <= radius²

result_r = alpha * C_r + (1 - alpha) * P_r     （g、b 同理）
result_w = alpha + P_w                         （alpha 分量直接累加）
```

其中 `(P_r, P_g, P_b)` 是像素当前颜色，`(C_r, C_g, C_b)` 是圆颜色。普通场景 `alpha = 0.5`；雪景的 `alpha` 和颜色由 `lookupColor` 根据到圆心的归一化距离决定（见 `shadePixel()` 里的注释）。

**关键：混合不满足交换律。** 同一个像素先被红圆覆盖再被蓝圆覆盖，与相反顺序结果不同。因此必须按输入给出的圆的顺序更新每个像素。只有当两个圆**不影响同一个像素**时，它们的处理顺序才无所谓。

在 `cudaRenderer.cu` 中，起始版本把每个圆分配给一个 CUDA 线程，每个线程遍历自己包围盒内的像素并调用 `shadePixel()`。请花时间阅读 `shadePixel()` 和 `kernelRenderCircles()`，并确认两件事：

1. `shadePixel()` 里“读像素 → 混合 → 写回”是普通读写，**不是原子的**。两个线程同时写同一像素会互相覆盖——这就是 `tutorial/race.cu` 演示的问题。
2. 不同圆对应的线程执行先后不确定，**不能保证按圆输入顺序更新像素**。即使每个像素的读-改-写是原子的，只要两个圆更新同一像素的顺序颠倒，半透明混合的结果就不对。

用 `./render -c rgb` 或 `./render -c rand10k -s 512` 可以看到“Mismatch detected at pixel ...”的报错；正常情况下 `-c` 会打印 `Correctness check passed`。用 `-r cuda rand10k` 输出图像会看到横向的条纹/噪点，因为大量重叠的圆在同一个像素上发生了竞争。

## 正确性要求（必须同时满足）

1. **原子性**：所有图像更新操作必须原子。临界区覆盖“读像素的 4 个 float → 与当前圆的贡献混合 → 写回”。
2. **顺序**：如果圆 1 和圆 2 都影响像素 P，那么圆 1 对 P 的更新必须先于圆 2。注意顺序要求**只针对同一个像素**：不影响同一像素的圆之间没有任何顺序约束。

违反任意一条，Part 3 最多得 12 分（原作业规定），所以先把正确性做扎实，再谈性能。

## 推荐的分步路线

### 第 0 步：先把问题和工具弄清楚（约 1 小时）

- 读 `refRenderer.cpp` 和 `cudaRenderer.cu`，能用自己的话解释 `shadePixel()` 为什么错。
- 跑 `./render -c rgb -s 256`，看失败信息；跑 `./render -r cpuref rgb` 得到正确图，`./render -r cuda rgb` 看错误图。
- 看 `benchmark.cu` 里如何计时：`clearImage`、`advanceAnimation`、`render` 分别计时，`checker.py` 取的是 `Total:` 那一行（等于这组操作的总和，包括 `cudaDeviceSynchronize()`）。`checker.py` 用 `-b 0:4` 跑 4 帧的平均时间，3 次取最小值。
- 了解 `circleBoxTest.cu_inl` 的两个函数：`circleInBoxConservative()`（便宜、保守：可能相交）和 `circleInBox()`（精确判断圆是否与矩形相交）。它们接受圆心的归一化坐标、半径和矩形边界。

### 第 1 步：一个“一定正确但很慢”的基线

最简单、而且天然同时满足原子性和顺序的做法是**像素并行**：

```text
每个线程负责一个像素：
    float4 accum = 读初始像素颜色（或者由 clearImage 之后的值开始）
    按 i = 0 .. numCircles-1 的顺序遍历所有圆：
        如果像素中心在圆 i 内：
            accum = blend(circle i, accum)     // 在寄存器里累加
    把 accum 写回图像一次
```

- 每个像素只被一个线程写 → 不需要任何原子操作。
- 同一个像素按圆下标递增的顺序处理 → 自动满足顺序要求。
- 建议先在寄存器里用局部 `float4` 累加，循环结束后只写全局内存一次（原题提示：`shadePixel()` 每次读-写全局内存很浪费）。

这个版本在 `rgb`（3 个圆）上很快、结果正确，但在 `rand10k`（1 万个圆）、`rand1M` 上会慢得无法接受：1M 像素 × 1M 圆 = 10¹² 次测试。**这一步的价值是得到一个可验证正确性的参照**，然后针对它的瓶颈优化：每个像素其实只需要看“包围盒覆盖这个像素”的少数圆。

> 请先自己实现并跑通 `./render -c rgb -s 256`、`./render -c rand10k -s 256`，再继续。

### 第 2 步：利用空间局部性——把圆分到屏幕 tile

关键观察（原题提示：“渲染中是否存在数据复用？”）：一个大圆只覆盖屏幕的一小部分，屏幕上一个 tile 也只被一部分圆的包围盒覆盖。把图像分成 `T×T` 像素的 tile，问题就变成“每个 tile 只需要看与它相交的圆”。`circleInBoxConservative()` 是便宜的第一步筛选。

有两种常见的可行方向，**二选一即可**：

#### 方向 A：按 tile 分 block，block 内按顺序处理圆（适合新手，使用 `exclusiveScan.cu_inl`）

- 一个 CUDA block 负责一个 tile 的像素（例如 tile 为 16×16 或 32×32，block 线程数 = tile 像素数或其倍数；若 block 线程数 = tile 像素数，每个线程负责一个像素，像素间的局部性和合并访存较好）。
- 每个线程在**寄存器**里维护自己像素的 `float4` 累加器，最后写回一次。
- block 一起、按全局圆顺序遍历所有圆：每轮合作检查 `SCAN_BLOCK_DIM` 个圆的包围盒是否与这个 tile 相交（每个线程检查一个圆，代价低），用一个 `0/1` 的共享内存数组记录“相交/不相交”，用 `exclusiveScan.cu_inl` 的 `sharedMemExclusiveScan()` 做前缀和，把相交的圆压缩到共享内存的紧凑列表里（保持圆的原始顺序），然后 block 里所有像素线程按这个列表顺序依次更新自己的像素。
- 这样**不需要原子操作**，因为每个像素只由 block 里的一个线程写；顺序也天然保持，因为圆是按 global index 递增检查并处理的。
- 这个方向的代价是每个 tile 都会扫一遍所有圆（测试次数 ≈ tile 数 × 圆数）。tile 越大，tile 数越少，扫描越便宜，但每个 tile 内要检查的像素/圆更多、共享内存和寄存器压力更大；tile 越小则相反。用实验找平衡点。
- `exclusiveScan.cu_inl` 的使用前必读其中的 REQUIREMENTS：
  - 数组长度必须是 2 的幂，且**必须等于 block 的线程数**（`SCAN_BLOCK_DIM`，≤ 1024）；
  - 三个数组都必须在 shared memory 中，`sScratch` 要有 `2*SCAN_BLOCK_DIM` 个元素；
  - `threadIndex` 必须是**线性**线程下标，且相邻 32 个线程属于同一个 warp（例如 `threadIdx.y * blockDim.x + threadIdx.x`，**不要**写成 `threadIdx.x * blockDim.y + threadIdx.y`）；
  - 需要 `#define SCAN_BLOCK_DIM ...` 后再 `#include "exclusiveScan.cu_inl"`；
  - 如果 block 是 2D 的，注意 warp 划分是按线性顺序的。

#### 方向 B：圆中心（circle-centric）+ 分桶 + 每像素更新

- 先构建每个 tile 的“相交圆列表”：对每个圆算它覆盖哪些 tile，统计每个 tile 的圆数 → 对所有 tile 计数做一次全局（或分块）前缀和得到偏移 → 把圆下标 scatter 到各 tile 的连续数组里。
- 然后每个像素线程（或 block）遍历自己 tile 的列表，在寄存器里累加。
- **陷阱**：scatter 时如果用 `atomicAdd` 往每个 tile 的列表里写，写入顺序是任意的，列表就不再按圆的输入顺序排列，直接导致混合结果错误（`checker.py` 会报错，而且错得很随机）。必须保证列表按圆下标递增：例如对每个 tile 的列表排序（列表一般不大，可以用 shared memory 排序），或者先分桶再按圆顺序稳定地写回。原题说“另一个流行的方案使用 Thrust 的前缀和”，指的就是这类分桶方案，但**顺序问题必须自己解决**。
- 内存：`rand1M`、`micro2M` 的圆很多，列表总长度可能远大于圆数（大圆会出现在很多 tile 里）。原题专门提醒：分配临时全局内存时检查 `cudaMalloc` 返回值，否则在显存小的机器（本机 MX450 只有 2 GB！）上会悄悄失败。

#### 方向 C（进阶）：圆中心 + 每像素锁/序列

保持起始代码的“一个线程一个圆”，给每个像素加原子锁保证原子性，再设计一种机制保证同一个像素的更新顺序（例如每个像素记录下一条期望的序列号，或把圆分批按顺序处理）。难点：

- 线程可能自旋等待，导致死锁（如果一个线程持锁等待另一个线程）或极差性能。
- 顺序条件必须对所有贡献同一像素的圆成立，而不仅是“两个相邻的圆”。
- `atomicAdd` 之类的原子操作本身不保证顺序。

原题建议：“先想清楚如何在并行方案中保证顺序，再考虑原子性问题（可能到那时原子性已经自动解决了）。” 方向 A 就是这种“顺序解决后原子性自然消失”的例子。

### 第 3 步：确认正确性

每改一次都跑：

```bash
make -j
./render -c rgb -s 256 -f /tmp/check
./render -c rand10k -s 256 -f /tmp/check
./render -c pattern -s 512 -f /tmp/check
./render -c snowsingle -s 512 -f /tmp/check
# 小规模都通过后再试大的（rand1M / micro2M 的 CPU 参考较慢）
./render -c rand100k -s 1024 -f /tmp/check
```

`-c` 的比较有 0.1 的容差并忽略 alpha；`rgb`/`pattern`/`rand10k` 最容易暴露顺序和原子性错误。随机种子可以用 `-S <seed>` 指定，`checker.py` 每次会随机取种子。

如果图像有错但 `-c` 没报错，可能是只在特定场景（比如雪景的 `lookupColor` 分支）或某条并行路径上出错；`snowsingle` 和 `biglittle` 是两个容易区分分支的场景。

### 第 4 步：性能优化

先跑一个或几个场景的基准，看看时间和参考差多少：

```bash
./render -b 0:4 rand10k -s 1024 -f ""
python3 checker.py --runs 1 rgb rand10k      # 只测指定场景、只跑 1 次，快速迭代
python3 checker.py                           # 完整 8 场景（较慢）
```

（`-f ""` 不写 PPM 文件，纯计时。省略 `-f` 会写文件，文件 I/O 时间不计入 `Total` 但会拖慢整体运行。）`checker.py` 默认行为与原作业一致：8 个场景 × 3 次取最小；你也可以传场景名和 `--runs` 做局部测试。

性能提示（来自原题和常见经验）：

- **减少全局内存流量**：每个像素的最终颜色只写一次；圆的数据读取尽量合并；`__constant__` 的 `cuConstRendererParams` 已经放好了参数和指针。
- **减少冗余计算**：只有与 tile/包围盒相交的圆才处理；圆半径很小或很大的场景（`rand1M` 大圆多，`micro2M` 圆极小但数量多）需要不同的 tile 大小和分配策略。
- **tile 大小和 block 大小**：做实验，例如 tile 16×16/32×32，block 256 线程，每线程 1 像素或 4 像素。记录你试过的参数和结果。
- **寄存器累加**：不要把像素颜色放在全局或 shared memory 里反复读写，放入寄存器，循环结束写一次。
- **避免不必要的同步**：`__syncthreads()` 在每次循环里都有成本，评估是否需要每轮都同步。
- **薄弱的场景**：`rgb`、`pattern` 圆很少，kernel 启动和清屏开销占主导；`rand1M`、`micro2M` 上临时结构的内存占用和构建开销占主导。`snowsingle` 的 `lookupColor`、`exp()` 计算较重，但像素覆盖范围大。
- **不要忘记 `clearImage()` 和 `advanceAnimation()` 的时间**也计入 `Total`（benchmark 分别打印 Clear/Advance/Render/Total）。不要通过削弱正确性来“提速”——`checker.py` 会先做正确性检查，错误直接 0 分。

参考时间（**仅作校准**：legion RTX 5060 Laptop，`render_ref_x86` 在同一台机器上，`-s 1024 -b 0:4`，1 次运行；不同次运行会有波动，你的参考值以 checker 打印的为准）：

| 场景 | T_ref (ms) |
|---|---|
| rgb | ~0.32 |
| rand10k | ~2.3 |
| rand100k | ~20.4 |
| pattern | ~0.46 |
| snowsingle | ~11.7 |
| biglittle | ~11.6 |
| rand1M | ~129 |
| micro2M | ~191 |

评分规则（原作业）：每个场景 2 分正确性 + 7 分性能（共 9 分 × 8 场景 = 72 分）。性能分：`T <= 1.20 * T_ref` 得满 7 分；`T >= 10 * T_ref` 得 0 分；中间按 `7 * T_ref / T` 计算。

> 注意：`checker.py` 每次会先删掉 `logs/` 并重建；正确性日志在 `logs/correctness_<scene>.log`，计时日志在 `logs/time_<scene>.log`。

## 关于报告（13 分）

除代码外，你需要交一份清晰的说明，可以写 `writeup.pdf` 或 `writeup.md`。原作业要求的内容：

1. 在开头写姓名/学号（以及合作者，如果有）。
2. 粘贴你跑 `checker.py` 得到的完整分数表，并**注明跑代码的机器**（legion RTX 5060 8 GB / 本机 MX450 2 GB）和 CUDA 版本。可以用 `./scripts/machine_info.sh` 的输出作为机器信息。
3. 说明你如何分解问题、如何把工作分配给 thread block 和线程（也许还有 warp）。
4. 说明同步发生在哪里（`__syncthreads`、kernel 边界、原子操作等）。
5. 你做了哪些减少通信/同步/全局内存带宽的工作。
6. 简述你如何走到最终方案：试过哪些其他方案、它们为什么不好（用测量数据支持，例如“我测了 tile=8/16/32 下 rand10k 的时间分别是……”）。
7. （如果有）Part 1 的两个问题和 Part 2 的成绩。

按“怎么想 — 怎么测 — 数据是什么 — 结论”的结构写会很清楚，和 Assignment 2 报告的要求一致。

## 加分（可选，最多 10 分）

- 显著超过满分要求性能的方案（最多 5 分，需要充分解释你的方法和测量）。
- 高质量的纯 CPU 并行渲染器实现（SIMD 向量化 + 多线程），并分析 CPU 与 GPU 实现性能差异的原因（最多 5 分）。可以复用 Assignment 1 的 pthreads/ISPC/AVX 经验；在 CPU 实现里同样要保证像素更新的原子性和顺序（用分块或每线程一个区域更容易）。
- Part 2 的 Thrust 竞争力实现（最多 2 分，见 scan README）。

## 常见错误

- **在寄存器里累加后忘记写回**，或把 alpha 通道写错（`result_w = alpha + existing_w`）。
- **用 `float` 坐标和整数像素坐标混用**：像素中心是 `(x + 0.5) / width` 这样的归一化坐标，注意和 `refRenderer.cpp` 完全一致。
- **把 `shadePixel()` 留作临界区**：原子操作只能保护一个 float/整数，四个 float 的混合不是一条原子指令；要么用锁/序列（方向 C），要么彻底消除并发写（方向 A/B 的每个像素单线程）。
- **`__syncthreads()` 放在分支里导致死锁**（不同线程走不同分支、有的线程不执行到 barrier）。
- **使用 `exclusiveScan.cu_inl` 时 block 线程数不等于 scan 长度、长度不是 2 的幂、或线性线程下标顺序错误**（见上面的 REQUIREMENTS）。
- **tile 与圆的相交测试用错坐标**：`circleInBoxConservative` 接受的是归一化坐标（0..1），不是像素坐标；别忘了把 tile 的像素边界除以图像尺寸。
- **圆在屏幕外**（包围盒 clamp 到图像边界时可能出现负的 min/max）：参考 `kernelRenderCircles()` 里的 clamp 写法，空 tile/空 bounding box 不要越界访问；`p.x, p.y` 可以为负或 >1。
- **显存不足**：`rand1M`/`micro2M` 的临时数组不要无脑分配 `numCircles * imageWidth * imageHeight` 大小的东西；检查每个 `cudaMalloc` 的返回值。
- **忘记 `cudaDeviceSynchronize()`** 在计时或 `cudaMemcpy` 之前（`benchmark.cu` 已经替你做了 kernel 之后的同步，但你自己新写的 host 代码里复制结果前要注意）。
- **改动 `benchmark.cu` / `checker.py` 的评分逻辑**：不要这样做，评分会重新运行原始检查逻辑。
- **用 `-s` 不是 256 倍数的尺寸**做性能测试：评分只测 256 倍数，其他尺寸可能触发性能不具代表性的路径。
- **在 legion 和本机之间混比绝对时间**：只比较各自机器上的 `T_ref` 和加速比。
- **交互模式 `-i` 在远端失败**：这是无头环境的预期行为；用 `-f` 输出 PPM 并用 `-c` 检查。

## 交付与自检

- [ ] `make -C saxpy`、`make -C scan`、`make -C render`、`make -C tutorial` 在目标机器上都成功。
- [ ] `./render -c <scene>` 对 `rgb`、`rand10k`、`pattern`、`rand100k`、`snowsingle`、`biglittle`、`rand1M`、`micro2M` 都通过（大场景可以先用小尺寸验证算法，再跑 checker 的 1024）。
- [ ] `python3 checker.py` 给出完整分数表，记入报告。
- [ ] `python3 ../scan/checker.py scan` 与 `find_repeats` 通过。
- [ ] 报告包含机器信息、分数表、设计说明、同步点、优化过程和尝试过的失败方案。
- [ ] 代码里没有针对场景名或机器硬编码的作弊逻辑；保持 `cudaRenderer.h` 公共接口兼容。
