# VC Constraint Solver

硬件性能约束求解器，基于 Roofline 模型对 AI 加速器和 LLM 推理场景进行性能分析。

## 文件结构

```
constraint_solver.py          # 核心求解器（ML/PL 平衡方程，矩阵维度约束）
example_constraint_usage.py   # 使用示例（运行入口）
visualize_constraints.py      # 约束可视化
plot_latency_3d.py            # 3D 延迟图
```

## 快速运行

```bash
python example_constraint_usage.py
```

当前默认运行 `example7_summary()`（DeepSeek R1 综合分析），在文件末尾的 `__main__` 块中可切换到其他示例。

---

## 示例说明

### Example 1–4：硬件约束基础计算

针对 AI 加速器芯片设计的矩阵计算约束分析，基于 `ConstraintSolver` 类。

| 示例 | 内容 |
|------|------|
| Example 1 | 给定张量维度和 TC 性能，计算所需 VPU 性能（`VPU_TFLOPC`） |
| Example 2 | 求解 ML=PL 的均衡配置（Memory Latency = Processing Latency） |
| Example 3 | 完整约束求解，输出 TC/VPU OPS、memBW 等全部约束结果 |
| Example 4 | 扫描分析：遍历 matrixM/N 维度，观察 TC/VPU 性能变化规律 |

---

### Example 5：DeepSeek R1 Decode 吞吐分析（新增）

**问题**：1 TB/s 访存带宽下，推理 DeepSeek R1 的算力理想值和 Decode 吞吐是多少？

**模型**：Roofline（屋顶线）模型，Decode 阶段为 GEMV（内存瓶颈）。

**关键架构参数**：

| 参数 | 值 |
|------|----|
| 总参数量 | 671B |
| 每 token 激活参数 | 37B（MoE top-8/256） |
| Transformer 层数 | 61 |
| MLA KV 压缩维度 | 512（FP16） |
| 访存带宽 | 1024 GB/s（1 TB/s） |

**核心公式**：
```
AI (算术强度) = 2 FLOP/byte  (FP8) / 1 FLOP/byte (BF16)
Throughput    = BW / bytes_per_token         (内存瓶颈时)
Balance point = BW × AI                     (Roofline 平衡点)
```

**结论（FP8，batch=1）**：
- Decode 吞吐 ≈ **27.5 tok/s**（纯带宽限制）
- 算力理想值（balance point）≈ **2 TFLOPS FP8**

**延迟影响（4 μs/次访问）**：

每 token 约 2018 次事务，固定延迟开销 ≈ 8.07 ms。
- batch=1：吞吐下降约 18%（27.5 → 22.5 tok/s）
- batch≥32：权重复用摊薄延迟，影响 < 5%

---

### Example 6：DeepSeek R1 Prefill 吞吐分析（新增）

**问题**：相同配置下，Prefill（TTFT）吞吐是多少？

**Prefill vs Decode 的本质区别**：

| 阶段 | 操作类型 | 算术强度 AI | 瓶颈 |
|------|----------|------------|------|
| Decode | GEMV（矩阵×向量） | ~2 FLOP/byte（固定） | 内存带宽 |
| Prefill | GEMM（矩阵×矩阵） | ~2L FLOP/byte（随 prompt 长度线性增长） | 短 prompt 内存，长 prompt 算力 |

**平衡点 L\***（prompt 长度低于此值为内存瓶颈，高于此值为算力瓶颈）：
```
L* = Peak_FLOPS × Ap × bpp / (2 × Ap × BW - Peak_FLOPS × kv_per_tok)
```

**FP8 + 2000 TFLOPS 时**：L* ≈ 978 tokens

**吞吐对比**：
- Prefill（L=4096）：~27,000 tok/s
- Decode（batch=1）：~28 tok/s
- Prefill 约比 Decode **快 1000×**

---

### Example 7：DeepSeek R1 综合分析（新增，当前默认运行）

汇总前三个问题的完整答案，分四节输出：

#### ① 算力理想值

不同精度下的 Roofline balance point（AI × BW）：

| 精度 | 算力平衡点 |
|------|-----------|
| BF16/FP16 | ~1 TFLOPS |
| FP8 | ~2 TFLOPS |
| INT4 | ~4 TFLOPS |

> 低于此算力则算力闲置，高于此算力则带宽成为唯一瓶颈。

#### ② Decode 吞吐

batch 从 1 到 64 的吞吐扫描（带/不带 4 μs 延迟模型），各精度对比。

#### ③ Prefill 吞吐

FP8 精度下，不同 Peak FLOPS（500/1000/2000/4000 TFLOPS）和 prompt 长度（64~8192）的 TTFT 和 tok/s 扫描表。

#### ④ 4K 上下文 1s 内完成 Prefill — 反推所需算力（新增）

**问题**：保证 4096 token prompt 在 1 秒内完成 Prefill，最低需要多少算力？

**推导**：
```
TTFT = max(t_bw, t_cmp) + t_lat ≤ 1000 ms

t_bw  = (权重 37GB + KV 256MB) / 1024 GB/s ≈ 36.4 ms
t_lat = 2018 事务 × 4 μs = 8.07 ms
t_cmp ≤ 1000 - 8.07 = 991.9 ms

Peak_FLOPS ≥ 2 × 37B × 4096 / 0.9919 s ≈ 305.6 TFLOPS (FP8)
```

**结论**：

| TTFT 目标 | 所需最低算力（FP8） |
|-----------|-------------------|
| 5000 ms | 61 TFLOPS |
| 1000 ms | **306 TFLOPS** |
| 500 ms | 616 TFLOPS |
| 200 ms | 1579 TFLOPS |
| 100 ms | 3297 TFLOPS |
| 50 ms | 7229 TFLOPS |

> **物理下限**：44.5 ms（带宽 + 延迟决定，算力再强也无法突破）

---

## 依赖

```bash
pip install sympy numpy
```
