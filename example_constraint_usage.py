#!/usr/bin/env python3
"""
约束求解器使用示例
演示如何使用constraint_solver.py求解硬件设计约束
"""

from constraint_solver import ConstraintSolver

def example1_basic_calculation():
    """Example 1: Basic calculation - Calculate VPU performance given tensor dimensions and TC performance"""
    print("=" * 60)
    print("Example 1: Calculate VPU_TFLOPC")
    print("=" * 60)
    
    solver = ConstraintSolver()
    
    tensorM = 256
    tensorK = 256
    tensorN = 256
    TC_TFLOPC = 1000
    macro_ops = 10.0  # 宏指令需要消耗的op数（默认10，如softmax需要10op）
    
    VPU_TFLOPC = solver.solve_for_vpu_tflopc(tensorM, tensorK, tensorN, TC_TFLOPC, macro_ops=macro_ops)
    
    print(f"Input:")
    print(f"  tensorM = {tensorM}")
    print(f"  tensorK = {tensorK}")
    print(f"  tensorN = {tensorN}")
    print(f"  TC_TFLOPC = {TC_TFLOPC} OPs/Cycle")
    print()
    
    print(f"Results:")
    print(f"  VPU_TFLOPC = {VPU_TFLOPC:.6f} OPs/Cycle")
    
    frequency_ghz = 1.0
    TC_OPS = solver.calculate_tc_ops(TC_TFLOPC, frequency_ghz)
    VPU_OPS = solver.calculate_vpu_ops(VPU_TFLOPC, frequency_ghz)
    TC_TOPS = TC_OPS / 1e12
    VPU_GOPS = VPU_OPS / 1e9
    print(f"  TC_OPS = {TC_OPS:.2e} ops/s = {TC_TOPS:.6f} TOPS (at {frequency_ghz} GHz)")
    print(f"  VPU_OPS = {VPU_OPS:.2e} ops/s = {VPU_GOPS:.6f} GOPS (at {frequency_ghz} GHz)")
    print()


def example2_balanced_config():
    """Example 2: Solve balanced configuration where ML = PL"""
    print("=" * 60)
    print("Example 2: Balanced Configuration (ML = PL)")
    print("=" * 60)
    
    solver = ConstraintSolver()
    
    tensorM = 1024
    tensorK = 1024
    tensorN = 2048
    TC_TFLOPC = 1000
    macro_ops = 10.0  # 宏指令需要消耗的op数（默认10，如softmax需要10op）
    
    results = solver.solve_balanced_config(tensorM, tensorK, tensorN, TC_TFLOPC, macro_ops=macro_ops)
    
    print(f"Input:")
    print(f"  tensorM = {tensorM}")
    print(f"  tensorK = {tensorK}")
    print(f"  tensorN = {tensorN}")
    print(f"  TC_TFLOPC = {TC_TFLOPC} OPs/Cycle")
    print()
    
    print(f"Results:")
    print(f"  VPU_TFLOPC = {results['VPU_TFLOPC']:.6f} OPs/Cycle")
    
    if 'TC_OPS' in results and 'VPU_OPS' in results:
        freq = results.get('frequency_ghz', 1.0)
        TC_OPS = results['TC_OPS']
        VPU_OPS = results['VPU_OPS']
        TC_TOPS = TC_OPS / 1e12
        VPU_GOPS = VPU_OPS / 1e9
        print(f"  TC_OPS = {TC_OPS:.2e} ops/s = {TC_TOPS:.6f} TOPS (at {freq} GHz)")
        print(f"  VPU_OPS = {VPU_OPS:.2e} ops/s = {VPU_GOPS:.6f} GOPS (at {freq} GHz)")
    
    print(f"  ML = {results['ML']:.6f}")
    print(f"  PL = {results['PL']:.6f}")
    print(f"  ML = PL: {'✓' if results['ML_equals_PL'] else '✗'}")
    print()


def example3_full_constraints():
    """Example 3: Full constraint solving with all parameters"""
    print("=" * 60)
    print("Example 3: Full Constraint Solving")
    print("=" * 60)
    
    solver = ConstraintSolver()
    
    # 输入参数
    tensorM = 128
    tensorK = 64
    tensorN = 128
    matrixM = 8
    matrixN = matrixM
    redDim = 32
    frequency_ghz = 2.0
    tc_input_dtype = "FP8"
    tc_output_dtype = "FP16"
    vpu_dtype = "FP16"
    macro_ops = 1.0  # 宏指令需要消耗的op数（默认10，如softmax需要10op）
    
    results = solver.solve_with_matrix_dims(
        tensorM=tensorM,
        tensorK=tensorK,
        tensorN=tensorN,
        matrixM=matrixM,
        matrixN=matrixN,
        redDim=redDim,
        frequency_ghz=frequency_ghz,
        tc_input_dtype=tc_input_dtype,
        tc_output_dtype=tc_output_dtype,
        vpu_dtype=vpu_dtype,
        macro_ops=macro_ops
    )
    
    print(f"Input:")
    print(f"  tensorM = {tensorM}, tensorK = {tensorK}, tensorN = {tensorN}")
    print(f"  matrixM = {matrixM}, matrixN = {matrixN}, redDim = {redDim}")
    print(f"  frequency = {frequency_ghz} GHz")
    print(f"  TC input dtype = {tc_input_dtype}, output dtype = {tc_output_dtype}")
    print(f"  VPU dtype = {vpu_dtype}")
    print()
    
    print(f"Results:")
    print(f"  TC_TFLOPC = {results['TC_TFLOPC']} OPs/Cycle")
    print(f"  VPU_TFLOPC = {results['VPU_TFLOPC']} OPs/Cycle")
    
    if 'TC_TOPS' in results and 'VPU_GOPS' in results:
        print(f"  TC_TOPS = {results['TC_TOPS']:.6f} TOPS")
        print(f"  VPU_GOPS = {results['VPU_GOPS']:.6f} GOPS")
    print(f"  memBW = {results['memBW']:.6f} GB/s")
    print(f"  ML = {results['ML']:.6f}")
    print(f"  PL = {results['PL']:.6f}")
    print(f"  ML = PL: {'✓' if results['ML_equals_PL'] else '✗'}")
    print()


def example4_sweep_analysis():
    """Example 4: Parameter sweep analysis - Scan matrixM and matrixN values"""
    print("=" * 80)
    print("Example 4: Parameter Sweep Analysis")
    print("=" * 80)
    
    solver = ConstraintSolver()
    
    # 固定tensor维度
    tensorM = 128
    tensorK = 64
    tensorN = 128
    frequency_ghz = 2.0
    redDim = 32
    
    # 扫描matrixM和matrixN（从小值开始，2的幂次）
    matrixM_values = [4, 8, 16, 32, 64]
    matrixN_values = [4, 8, 16, 32, 64]
    
    print("Analysis: Impact of matrixM and matrixN on VPU_TFLOPC")
    print(f"Fixed parameters: tensorM={tensorM}, tensorK={tensorK}, tensorN={tensorN}, redDim={redDim}")
    print("Scanning: matrixM and matrixN values")
    print()
    print("Key observation: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK")
    print("  - TC_TFLOPC = matrixM * matrixN * redDim")
    print("  - macro_ops = 10.0 (宏指令需要消耗的op数，如softmax需要10op)")
    print("  - matrixM and matrixN directly affect TC_TFLOPC, which affects VPU_TFLOPC")
    print()
    
    header = f"{'matrixM':<10} {'matrixN':<10} {'TC_TOPS':<15} {'VPU_GOPS':<15} {'VPU/TC':<10} {'ML':<12} {'PL':<12} {'ML=PL':<8}"
    print(header)
    print("-" * len(header))
    
    # 宏指令需要消耗的op数（默认10，如softmax需要10op）
    macro_ops = 8.0
    
    for matrixM in matrixM_values:
        for matrixN in matrixN_values:
            # 计算TC_TFLOPC
            TC_TFLOPC = solver.calculate_tc_tflopc(matrixM, matrixN, redDim)
            
            # 计算TC_TOPS
            TC_OPS = solver.calculate_tc_ops(TC_TFLOPC, frequency_ghz)
            TC_TOPS = TC_OPS / 1e12
            
            # 从ML = PL约束推导VPU_TFLOPC
            VPU_TFLOPC = solver.solve_for_vpu_tflopc(
                tensorM, tensorK, tensorN, 
                TC_TFLOPC=TC_TFLOPC,
                macro_ops=macro_ops
            )
            
            # 计算VPU_GOPS
            VPU_OPS = solver.calculate_vpu_ops(VPU_TFLOPC, frequency_ghz)
            VPU_GOPS = VPU_OPS / 1e9
            
            # 计算ML和PL
            # 注意：PL的计算需要使用macro_ops参数
            ML = (tensorM * tensorK * tensorN) / TC_TFLOPC
            PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
            
            # VPU/TC比例（基于OPS）
            vpu_tc_ratio = VPU_GOPS * 1e9 / (TC_TOPS * 1e12)  # GOPS/TOPS转换为比例
            
            ml_eq_pl = "✓" if abs(ML - PL) < 1e-6 else "✗"
            
            print(f"{matrixM:<10} {matrixN:<10} "
                  f"{TC_TOPS:<15.6f} {VPU_GOPS:<15.2f} {vpu_tc_ratio:<10.4f} "
                  f"{ML:<12.2f} {PL:<12.2f} {ml_eq_pl:<8}")
    
    print()
    print("Analysis:")
    print("-" * 80)
    print("1. matrixM and matrixN impact on TC_TFLOPC:")
    print("   - Formula: TC_TFLOPC = matrixM * matrixN * redDim")
    print("   - When matrixM or matrixN doubles, TC_TFLOPC doubles")
    print()
    print("2. matrixM and matrixN impact on VPU_TFLOPC:")
    print("   - Formula: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK")
    print("   - VPU_TFLOPC is proportional to TC_TFLOPC")
    print("   - When TC_TFLOPC doubles, VPU_TFLOPC doubles")
    print()
    print("3. Summary:")
    print("   - matrixM↑ or matrixN↑ -> TC_TFLOPC↑ -> VPU_TFLOPC↑ -> VPU_GOPS↑")
    print("   - Larger matrix dimensions require higher VPU performance")
    print()


def example5_deepseek_r1_inference():
    """
    Example 5: DeepSeek R1 inference performance analysis under 1 TB/s memory bandwidth
    
    Roofline model applied to LLM autoregressive decode phase:
      - Decode is memory-bandwidth-bound at small batch sizes
      - Memory traffic ≈ active_params × bytes_per_param  (weights dominate)
      - FLOPs per token ≈ 2 × active_params  (MVM approximation)
      - Arithmetic Intensity (AI) = FLOPs / Bytes = 2 / bytes_per_param
      - Throughput (tokens/s) = BW / bytes_per_token  (at batch=1)
      - Balance point: Peak_FLOPS = BW × AI  (roofline equilibrium)
    """
    print("=" * 80)
    print("Example 5: DeepSeek R1 Inference — 1 TB/s Memory Bandwidth Analysis")
    print("=" * 80)

    # ── DeepSeek R1 / DeepSeek-V3 architecture parameters ─────────────────────
    TOTAL_PARAMS   = 671e9   # 671B total parameters
    ACTIVE_PARAMS  = 37e9    # ~37B activated per token (MoE top-8/256 routing)
    NUM_LAYERS     = 61      # transformer layers
    KV_LATENT_DIM  = 512     # MLA compressed KV latent dimension per layer
    MEM_BW_GBS     = 1024.0  # 1 TB/s ≈ 1024 GB/s

    print("\n[DeepSeek R1 Key Architecture]")
    print(f"  Total parameters       : {TOTAL_PARAMS/1e9:.0f}B")
    print(f"  Active params/token    : {ACTIVE_PARAMS/1e9:.0f}B  (MoE top-8 of 256 experts)")
    print(f"  Transformer layers     : {NUM_LAYERS}")
    print(f"  KV compression (MLA)   : {KV_LATENT_DIM} latent dim/layer")
    print(f"  Memory bandwidth       : {MEM_BW_GBS:.0f} GB/s  (1 TB/s)")

    # ── Precision scenarios ────────────────────────────────────────────────────
    precisions = {
        "BF16/FP16": 2.0,   # 2 bytes per parameter
        "FP8"      : 1.0,   # 1 byte per parameter
        "INT4"     : 0.5,   # 0.5 bytes per parameter
    }

    # ── KV cache traffic (MLA — compressed, small relative to weights) ─────────
    # Per generated token: need to read ALL past KV context
    # For context_len tokens: kv_bytes = context_len × NUM_LAYERS × KV_LATENT_DIM × 2 (FP16)
    CONTEXT_LEN  = 4096  # typical context length
    KV_BYTES_FP16 = CONTEXT_LEN * NUM_LAYERS * KV_LATENT_DIM * 2  # FP16 KV latent
    KV_GB         = KV_BYTES_FP16 / 1e9

    print(f"\n[KV Cache Traffic @ context={CONTEXT_LEN}]")
    print(f"  MLA latent KV (FP16)   : {KV_GB*1024:.2f} MB  (≪ weights, negligible)")

    # ── Per-token analysis ─────────────────────────────────────────────────────
    print("\n" + "─" * 76)
    print(f"  {'Precision':<10} {'Bytes/token':>12}  {'AI(FLOP/B)':>11}  "
          f"{'Tok/s @B=1':>11}  {'Balance FLOPS':>15}")
    print("─" * 76)

    flops_per_token = 2.0 * ACTIVE_PARAMS       # MVM approximation

    precision_results = {}
    for prec, bpp in precisions.items():
        weight_bytes   = ACTIVE_PARAMS * bpp     # bytes to stream for weights
        total_bytes    = weight_bytes + KV_BYTES_FP16  # weights + KV cache
        total_gb       = total_bytes / 1e9

        ai             = flops_per_token / total_bytes        # FLOP/byte
        tokens_per_s   = (MEM_BW_GBS * 1e9) / total_bytes    # batch=1
        balance_tflops = (MEM_BW_GBS * 1e9) * ai / 1e12      # roofline balance

        precision_results[prec] = {
            "bytes_gb"      : total_gb,
            "ai"            : ai,
            "tokens_per_s"  : tokens_per_s,
            "balance_tflops": balance_tflops,
        }

        bal_str = f"{balance_tflops:.3f} TFLOPS"
        print(f"  {prec:<10} {total_gb:>10.2f} GB  {ai:>11.2f}  "
              f"{tokens_per_s:>11.1f}  {bal_str:>15}")

    # ── Batch-size sweep (FP8 scenario, varying target peak compute) ───────────
    print("\n" + "─" * 76)
    print("Batch-size sweep — FP8 weights, 1 TB/s BW (assume 2000 TFLOPS peak)")
    print("─" * 76)
    print(f"  {'Batch':>5}  {'Tok/s (actual)':>14}  {'Req. TFLOPS':>12}  {'Bottleneck':>14}")
    print("─" * 76)

    fp8_bpp          = 1.0
    bytes_B1         = ACTIVE_PARAMS * fp8_bpp + KV_BYTES_FP16
    ai_fp8           = flops_per_token / bytes_B1
    TARGET_PEAK_TFLOPS = 2000.0   # hypothetical chip peak

    for batch in [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048]:
        req_tflops       = batch * ai_fp8 * (MEM_BW_GBS * 1e9) / 1e12
        tok_mem          = (MEM_BW_GBS * 1e9) / bytes_B1           # memory-bound tok/s
        tok_compute      = TARGET_PEAK_TFLOPS * 1e12 / flops_per_token  # compute-bound tok/s
        actual_tokens    = min(tok_mem * batch, tok_compute)        # total throughput
        bottleneck       = "compute-bound" if req_tflops > TARGET_PEAK_TFLOPS else "memory-bound"

        print(f"  {batch:>5}  {actual_tokens:>14.1f}  {req_tflops:>12.1f}  {bottleneck:>14}")

    # ── Summary ────────────────────────────────────────────────────────────────
    r_fp16 = precision_results["BF16/FP16"]
    r_fp8  = precision_results["FP8"]
    r_int4 = precision_results["INT4"]

    print("\n" + "=" * 80)
    print("SUMMARY — DeepSeek R1 Inference @ 1 TB/s (1024 GB/s)")
    print("=" * 80)
    print(f"""
  Model active weight traffic per token:
    BF16/FP16 : {r_fp16['bytes_gb']:.2f} GB/token  →  Ideal throughput = {r_fp16['tokens_per_s']:.1f} tokens/s (batch=1)
    FP8       : {r_fp8 ['bytes_gb']:.2f} GB/token  →  Ideal throughput = {r_fp8 ['tokens_per_s']:.1f} tokens/s (batch=1)
    INT4      : {r_int4['bytes_gb']:.2f} GB/token  →  Ideal throughput = {r_int4['tokens_per_s']:.1f} tokens/s (batch=1)

  Arithmetic Intensity (Roofline AI):
    BF16/FP16 : {r_fp16['ai']:.2f} FLOP/byte   →  Balance compute = {r_fp16['balance_tflops']:.2f} TFLOPS
    FP8       : {r_fp8 ['ai']:.2f} FLOP/byte   →  Balance compute = {r_fp8 ['balance_tflops']:.2f} TFLOPS
    INT4      : {r_int4['ai']:.2f} FLOP/byte   →  Balance compute = {r_int4['balance_tflops']:.2f} TFLOPS

  Key Insight (Roofline Model):
    At batch=1, FP8:
      Memory-bound bottleneck kicks in when: Peak_FLOPS < BW × AI
      i.e., when chip compute < {r_fp8['balance_tflops']:.1f} TFLOPS
      → Any modern AI accelerator easily exceeds this; decode IS memory-bound.

    "算力理想值" (ideal/balanced compute for batch=B, FP8):
      Ideal_FLOPS = batch × AI × BW = batch × {r_fp8['ai']:.1f} FLOP/byte × 1024 GB/s
      batch= 1 → ~{1  * r_fp8['ai'] * MEM_BW_GBS / 1e3:.1f} TFLOPS (memory-bound below this)
      batch= 8 → ~{8  * r_fp8['ai'] * MEM_BW_GBS / 1e3:.1f} TFLOPS
      batch=32 → ~{32 * r_fp8['ai'] * MEM_BW_GBS / 1e3:.1f} TFLOPS
      batch=128→ ~{128* r_fp8['ai'] * MEM_BW_GBS / 1e3:.1f} TFLOPS

  Notes:
    - KV cache (MLA compressed): {KV_GB*1024:.1f} MB for {CONTEXT_LEN}-token context (negligible vs. weights)
    - FLOPs/token = 2 × {ACTIVE_PARAMS/1e9:.0f}B active params = {flops_per_token/1e9:.0f} GFLOPS
    - Throughput above is per-device; multi-chip setups scale linearly.
""")

    # ── Latency Impact Analysis (4 μs per memory access) ──────────────────────
    #
    # 带宽模型（roofline）只计算"数据传输时间" t_bw = bytes / BW。
    # 每次独立内存访问还有一个固定启动延迟 t_lat_per_txn。
    # 真实耗时 = t_bw + N_txn × t_lat_per_txn
    #
    # "独立事务数" N_txn 的估算（每生成一个 token）：
    #   DeepSeek R1 每层: MLA 注意力矩阵 ~5 个 + MoE 8 个 expert × 3 矩阵 + 杂项 ~3 个 ≈ 32 个
    #   共 61 层 → 权重事务 ≈ 32 × 61 ≈ 1952 次
    #   KV cache (MLA 压缩后按层连续读): 61 次（每层一次 burst）
    #   嵌入层等: ~5 次
    #   合计 N_txn ≈ 2018 次，取整 ~2000
    #
    # 注：这是"每个权重矩阵 = 1 次事务"的合理粒度，
    #     对应 DMA/传输引擎 burst 启动开销，而非 cache-line 粒度。
    # ──────────────────────────────────────────────────────────────────────────

    LATENCY_US   = 4.0          # 每次访问延迟 (μs)
    N_TXN_WEIGHTS = 32 * NUM_LAYERS   # 每层约 32 个独立权重矩阵事务
    N_TXN_KV      = NUM_LAYERS        # KV cache 每层 1 次连续 burst
    N_TXN_MISC    = 5
    N_TXN_TOTAL   = N_TXN_WEIGHTS + N_TXN_KV + N_TXN_MISC
    t_latency_s   = N_TXN_TOTAL * LATENCY_US * 1e-6   # 延迟总开销 (秒)
    t_latency_ms  = t_latency_s * 1e3

    print("\n" + "=" * 80)
    print(f"LATENCY IMPACT ANALYSIS — 每次访问延迟 = {LATENCY_US:.0f} μs")
    print("=" * 80)
    print(f"""
  延迟模型:
    每个 token 的总耗时 = t_bandwidth + t_latency_overhead
      t_bandwidth    = bytes_per_token / BW
      t_latency      = N_transactions × latency_per_access

  独立内存事务数估算 (per token, batch=1):
    权重矩阵事务  : ~32 矩阵/层 × {NUM_LAYERS} 层 = {N_TXN_WEIGHTS} 次
    KV cache 事务 : {NUM_LAYERS} 层 × 1 burst/层  = {N_TXN_KV} 次  (MLA 压缩后连续存储)
    其他 (emb等)  : {N_TXN_MISC} 次
    合计 N_txn    : {N_TXN_TOTAL} 次
    延迟总开销    : {N_TXN_TOTAL} × {LATENCY_US:.0f} μs = {t_latency_ms:.2f} ms/token
""")

    print(f"  {'Precision':<10} {'t_BW (ms)':>10}  {'t_Lat (ms)':>11}  "
          f"{'t_Total (ms)':>13}  {'Tok/s (adj)':>12}  {'Tok/s (BW-only)':>16}  {'Degradation':>12}")
    print("  " + "─" * 88)
    for prec, bpp in precisions.items():
        total_bytes  = ACTIVE_PARAMS * bpp + KV_BYTES_FP16
        t_bw_ms      = (total_bytes / (MEM_BW_GBS * 1e9)) * 1e3
        t_total_ms   = t_bw_ms + t_latency_ms
        tok_s_adj    = 1.0 / (t_total_ms * 1e-3)
        tok_s_bw     = 1.0 / (t_bw_ms  * 1e-3)
        degradation  = (tok_s_bw - tok_s_adj) / tok_s_bw * 100
        print(f"  {prec:<10} {t_bw_ms:>10.2f}  {t_latency_ms:>11.2f}  "
              f"{t_total_ms:>13.2f}  {tok_s_adj:>12.1f}  {tok_s_bw:>16.1f}  {degradation:>11.1f}%")

    # 带延迟的 batch sweep (FP8)
    print(f"""
  ─────────────────────────────────────────────────────────────────────────────
  Batch sweep with latency — FP8, {LATENCY_US:.0f} μs/access, N_txn={N_TXN_TOTAL}
  ─────────────────────────────────────────────────────────────────────────────
  注: batch > 1 时，同一批请求共享同一次权重加载 (weight reuse)，
      延迟开销 N_txn × lat 被 batch 摊薄:
        t_total(B) = t_bw(B) + t_latency / batch  ... 近似 (权重 broadcast)
        实际吞吐 (tok/s) = batch / t_total(B)
""")
    fp8_bytes_per_token = ACTIVE_PARAMS * 1.0 + KV_BYTES_FP16
    t_bw_fp8_ms = (fp8_bytes_per_token / (MEM_BW_GBS * 1e9)) * 1e3

    print(f"  {'Batch':>5}  {'t_BW(B) ms':>11}  {'t_Lat_amort ms':>15}  "
          f"{'t_Total ms':>11}  {'Tok/s (BW+Lat)':>15}  {'Tok/s (BW-only)':>16}")
    print("  " + "─" * 82)
    for batch in [1, 2, 4, 8, 16, 32, 64, 128]:
        # bandwidth time scales with batch (more KV traffic), weights are shared
        t_bw_b_ms     = (ACTIVE_PARAMS * 1.0 + batch * KV_BYTES_FP16) / (MEM_BW_GBS * 1e9) * 1e3
        t_lat_amort   = t_latency_ms / batch   # 延迟被 batch 摊薄
        t_total_b_ms  = t_bw_b_ms + t_lat_amort
        tok_s_adj     = batch / (t_total_b_ms * 1e-3)
        tok_s_bw_only = batch / (t_bw_b_ms   * 1e-3)
        print(f"  {batch:>5}  {t_bw_b_ms:>11.2f}  {t_lat_amort:>15.3f}  "
              f"{t_total_b_ms:>11.2f}  {tok_s_adj:>15.1f}  {tok_s_bw_only:>16.1f}")

    # 结论
    t_bw_fp8_b1_ms  = t_bw_fp8_ms
    t_total_b1_ms   = t_bw_fp8_b1_ms + t_latency_ms
    tok_bw_only     = 1e3 / t_bw_fp8_b1_ms
    tok_with_lat    = 1e3 / t_total_b1_ms
    degrad_pct      = (tok_bw_only - tok_with_lat) / tok_bw_only * 100

    t_bw_fp8_b32_ms = (ACTIVE_PARAMS * 1.0 + 32 * KV_BYTES_FP16) / (MEM_BW_GBS * 1e9) * 1e3
    t_total_b32_ms  = t_bw_fp8_b32_ms + t_latency_ms / 32
    tok_b32_lat     = 32 / (t_total_b32_ms * 1e-3)
    tok_b32_bw      = 32 / (t_bw_fp8_b32_ms * 1e-3)
    degrad_b32      = (tok_b32_bw - tok_b32_lat) / tok_b32_bw * 100

    print(f"""
  结论 (FP8, {LATENCY_US:.0f} μs/access):
    ┌─────────────────────────────────────────────────────────────────────────┐
    │ batch=1:                                                                │
    │   纯带宽模型  → {tok_bw_only:6.1f} tok/s                                      │
    │   含延迟模型  → {tok_with_lat:6.1f} tok/s  (下降 {degrad_pct:.1f}%)                        │
    │   延迟开销    = {t_latency_ms:.2f} ms  vs  带宽时间 {t_bw_fp8_b1_ms:.2f} ms ({t_latency_ms/t_bw_fp8_b1_ms*100:.1f}% overhead)  │
    │                                                                         │
    │ batch=32 (延迟被摊薄):                                                  │
    │   纯带宽模型  → {tok_b32_bw:6.1f} tok/s                                      │
    │   含延迟模型  → {tok_b32_lat:6.1f} tok/s  (下降 {degrad_b32:.1f}%)                        │
    │                                                                         │
    │ 核心结论:                                                               │
    │   • batch=1 时 4μs 延迟带来 ~{degrad_pct:.0f}% 吞吐下降，影响显著            │
    │   • batch≥32 后延迟被权重复用摊薄，影响降至 <5%                          │
    │   • INT4 精度下带宽时间更短，延迟相对占比更高，影响最大                  │
    │   • 延迟不改变"算力理想值"(compute balance point)，只影响吞吐上限        │
    └─────────────────────────────────────────────────────────────────────────┘
""")


def example6_deepseek_r1_prefill():
    """
    Example 6: DeepSeek R1 Prefill (TTFT) throughput analysis under 1 TB/s BW

    Prefill vs Decode 的核心区别:
      Decode : matrix-VECTOR (GEMV), AI ≈ 2 FLOP/byte → 内存瓶颈
      Prefill: matrix-MATRIX (GEMM), AI ≈ 2L FLOP/byte → AI 随 prompt 长度 L 线性增长

    Prefill 每次处理 L 个 token 的计算:
      FLOPs      = 2 × active_params × L
      BW bytes   = weight_bytes + kv_write_bytes
                 = active_params × bpp  +  L × layers × kv_latent_dim × 2
      AI(L)      = FLOPs / bytes
      t_compute  = FLOPs / Peak_FLOPS
      t_bw       = bytes / BW
      TTFT       = max(t_compute, t_bw)          (单个请求首 token 延迟)
      Throughput = L / TTFT  (tokens/s)

    Balance point L*:  AI(L*) = Peak_FLOPS / BW
    → below L*: memory-bound; above L*: compute-bound
    """
    print("=" * 80)
    print("Example 6: DeepSeek R1 Prefill Throughput — 1 TB/s BW")
    print("=" * 80)

    # ── Architecture (same as Example 5) ──────────────────────────────────────
    ACTIVE_PARAMS  = 37e9
    NUM_LAYERS     = 61
    KV_LATENT_DIM  = 512       # MLA compressed KV dim per layer (FP16)
    MEM_BW_GBS     = 1024.0    # 1 TB/s
    LATENCY_US     = 4.0       # per-transaction latency

    KV_BYTES_PER_TOKEN = NUM_LAYERS * KV_LATENT_DIM * 2   # ~62.5 KB / token (FP16 write)

    # Hypothetical peak compute targets to compare
    peak_tflops_list = [500, 1000, 2000, 4000]

    precisions = {"BF16/FP16": 2.0, "FP8": 1.0, "INT4": 0.5}

    print(f"""
  Prefill = GEMM (compute-friendly), Decode = GEMV (memory-bound)
  KV write per token : {NUM_LAYERS} layers × {KV_LATENT_DIM} latent × 2B = {KV_BYTES_PER_TOKEN/1024:.1f} KB/token (MLA FP16)
  Memory bandwidth   : {MEM_BW_GBS:.0f} GB/s (1 TB/s)
  Access latency     : {LATENCY_US:.0f} μs per transaction
""")

    # ── Balance point L* per precision per peak FLOPS ─────────────────────────
    # Solve: 2×Ap×L / (Ap×bpp + L×kv) = Pf / BW
    # → L* = Pf×Ap×bpp / (2×Ap×BW - Pf×kv)
    print("─" * 76)
    print("Balance point L* (prompt length where prefill flips memory→compute bound)")
    print("─" * 76)
    print(f"  {'Precision':<10}", end="")
    for pf in peak_tflops_list:
        print(f"  {pf} TFLOPS", end="")
    print()
    print("  " + "─" * 68)

    balance_points = {}   # balance_points[prec][pf] = L*
    for prec, bpp in precisions.items():
        print(f"  {prec:<10}", end="")
        balance_points[prec] = {}
        for pf in peak_tflops_list:
            pf_ops = pf * 1e12
            bw_ops = MEM_BW_GBS * 1e9
            denom  = 2 * ACTIVE_PARAMS * bw_ops - pf_ops * KV_BYTES_PER_TOKEN
            if denom <= 0:
                L_star = float('inf')
                print(f"    {'∞':>8}  ", end="")
            else:
                L_star = pf_ops * ACTIVE_PARAMS * bpp / denom
                print(f"  {L_star:>8.0f} tok", end="")
            balance_points[prec][pf] = L_star
        print()

    # ── Prefill throughput sweep: prompt length L, FP8, varying peak compute ──
    print()
    print("─" * 76)
    print("Prefill throughput (FP8 weights, 1 TB/s BW) — tok/s and TTFT")
    print("  Formula: t_total = max(weight_bytes/BW, 2×Ap×L/Peak_FLOPS) + latency_overhead")
    print("─" * 76)

    bpp_fp8 = 1.0
    weight_bytes_fp8 = ACTIVE_PARAMS * bpp_fp8

    # Per-prefill latency overhead:
    #   Weights: ~32 txn/layer × 61 layers = 1952 txn  (read once for all L tokens)
    #   KV write: 61 layer bursts (one per layer)
    #   Total ≈ 2018 txn  — same estimate as decode side
    N_TXN_PREFILL = 32 * NUM_LAYERS + NUM_LAYERS + 5
    t_lat_prefill_ms = N_TXN_PREFILL * LATENCY_US * 1e-3   # ms

    prompt_lengths = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    for pf in peak_tflops_list:
        pf_ops = pf * 1e12
        print(f"\n  Peak compute = {pf} TFLOPS  (L* ≈ {balance_points['FP8'][pf]:.0f} tokens for FP8)")
        print(f"  {'Prompt L':>9}  {'t_BW ms':>9}  {'t_Cmp ms':>9}  {'t_Lat ms':>9}  "
              f"{'TTFT ms':>9}  {'Prefill tok/s':>14}  {'Bottleneck':>13}")
        print("  " + "─" * 80)
        for L in prompt_lengths:
            flops_L     = 2.0 * ACTIVE_PARAMS * L
            kv_write_L  = L * KV_BYTES_PER_TOKEN
            mem_bytes_L = weight_bytes_fp8 + kv_write_L
            t_bw_ms     = mem_bytes_L / (MEM_BW_GBS * 1e9) * 1e3
            t_cmp_ms    = flops_L / pf_ops * 1e3
            t_ttft_ms   = max(t_bw_ms, t_cmp_ms) + t_lat_prefill_ms
            throughput  = L / (t_ttft_ms * 1e-3)
            bottleneck  = "compute" if t_cmp_ms >= t_bw_ms else "memory "
            print(f"  {L:>9}  {t_bw_ms:>9.2f}  {t_cmp_ms:>9.2f}  {t_lat_prefill_ms:>9.2f}  "
                  f"{t_ttft_ms:>9.2f}  {throughput:>14.0f}  {bottleneck:>13}")

    # ── Prefill vs Decode comparison (FP8, 2000 TFLOPS peak) ──────────────────
    TARGET_PF = 2000.0
    pf_ops    = TARGET_PF * 1e12
    L_star    = balance_points["FP8"][TARGET_PF]

    # Prefill throughput ceiling (compute-bound)
    prefill_ceil = pf_ops / (2 * ACTIVE_PARAMS)       # tok/s
    # Decode throughput ceiling (memory-bound, batch=1)
    decode_ceil  = MEM_BW_GBS * 1e9 / weight_bytes_fp8  # tok/s (ignoring small KV)

    # Prefill throughput at L = L_star
    flops_Lstar    = 2.0 * ACTIVE_PARAMS * L_star
    kv_Lstar       = L_star * KV_BYTES_PER_TOKEN
    mem_Lstar      = weight_bytes_fp8 + kv_Lstar
    t_bw_Lstar_ms  = mem_Lstar / (MEM_BW_GBS * 1e9) * 1e3
    t_cmp_Lstar_ms = flops_Lstar / pf_ops * 1e3

    print(f"""
{"=" * 80}
PREFILL vs DECODE COMPARISON — FP8, 1 TB/s BW, {TARGET_PF:.0f} TFLOPS peak
{"=" * 80}

  ┌─────────────────────────────────────────────────────────────────────────┐
  │  Phase    │ Bound         │ AI (FLOP/B) │ Throughput ceiling            │
  ├─────────────────────────────────────────────────────────────────────────│
  │  Decode   │ memory-bound  │  ~2.0       │ {decode_ceil:>7.0f} tok/s  (batch=1)      │
  │  Prefill  │ compute-bound │  ~2×L       │ {prefill_ceil:>7.0f} tok/s  (L >> L*)     │
  │           │ (L > L* ≈ {L_star:.0f}) │             │                               │
  └─────────────────────────────────────────────────────────────────────────┘

  关键对比:
    • Decode  吞吐 ≈    {decode_ceil:.0f} tok/s  → 受限于内存带宽 (每 token 加载全部权重)
    • Prefill 吞吐 ≈ {prefill_ceil:>6.0f} tok/s  → {prefill_ceil/decode_ceil:.0f}× faster, 受限于峰值算力

    • Prefill balance point (FP8, {TARGET_PF:.0f} TFLOPS):
        L* ≈ {L_star:.0f} tokens  ({t_bw_Lstar_ms:.1f} ms BW = {t_cmp_Lstar_ms:.1f} ms compute)
        短于 L* → 内存瓶颈，throughput ∝ L / t_bw (线性增长)
        长于 L* → 算力瓶颈，throughput → {prefill_ceil:.0f} tok/s (plateau)

    • 含 4μs 延迟 (N_txn={N_TXN_PREFILL}):
        延迟固定开销 = {t_lat_prefill_ms:.2f} ms (不随 L 增加)
        对长 prompt (L≥{L_star:.0f}) 影响: {t_lat_prefill_ms/(t_bw_Lstar_ms + t_lat_prefill_ms)*100:.1f}% overhead
        → Prefill 延迟影响 << Decode (长 prompt 时延迟被算力时间淹没)

    • 实际系统中 Prefill 和 Decode 通常分离部署 (disaggregated serving):
        Prefill node: 需要高算力 (TFLOPS)
        Decode  node: 需要高带宽 (TB/s)
""")


def example7_summary():
    """
    Example 7: 直接回答 —— 1 TB/s 访存带宽，推理 DeepSeek R1
      ① 算力理想值是多少？
      ② Decode 推理吞吐是多少？
      ③ Prefill 推理吞吐是多少？

    模型参数 (DeepSeek R1 / V3):
      总参数 671B, 每 token 激活 37B (MoE top-8/256)
      61 层 Transformer, MLA KV latent dim=512 (FP16 写入)
    """
    print("=" * 80)
    print("Example 7: 1 TB/s BW 推理 DeepSeek R1 — 算力理想值 & 吞吐汇总")
    print("=" * 80)

    # ── 模型常量 ───────────────────────────────────────────────────────────────
    ACTIVE_PARAMS      = 37e9          # 激活参数量
    NUM_LAYERS         = 61
    KV_LATENT_DIM      = 512           # MLA 压缩 KV latent dim (FP16)
    MEM_BW_GBS         = 1024.0        # 1 TB/s
    LATENCY_US         = 4.0           # 每次内存访问延迟 μs
    CONTEXT_LEN        = 4096          # 典型上下文长度 (decode 阶段)

    # 每 token KV 写入量 (prefill) / 读取量 (decode)
    KV_BYTES_PER_TOKEN = NUM_LAYERS * KV_LATENT_DIM * 2        # ~62.5 KB / token
    KV_DECODE_TOTAL    = CONTEXT_LEN * KV_BYTES_PER_TOKEN       # 4096 ctx KV 读取

    # 延迟总开销（每 token / 每次 prefill 固定）
    N_TXN = 32 * NUM_LAYERS + NUM_LAYERS + 5   # ≈ 2018 次独立事务
    t_lat_ms = N_TXN * LATENCY_US * 1e-3        # ms

    precisions = {"BF16/FP16": 2.0, "FP8": 1.0, "INT4": 0.5}

    # ── ① 算力理想值 (Roofline balance point) ────────────────────────────────
    # 定义: 使访存时间 == 计算时间 时所需的峰值算力
    # Decode (batch=B):
    #   t_bw  = B × bytes_per_token / BW
    #   t_cmp = B × 2 × Ap / Peak_FLOPS
    #   平衡: Peak_FLOPS_ideal = 2×Ap / bytes_per_token × BW = AI × BW
    # Prefill (prompt=L):
    #   AI(L) = 2×Ap×L / (Ap×bpp + L×KV_per_tok)
    #   平衡: Peak_FLOPS_ideal(L) = AI(L) × BW

    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  ① 算力理想值 (Peak Compute Balance Point) — 访存与计算刚好平衡         │
  │     定义: Ideal_FLOPS = AI × BW                                          │
  │     含义: 芯片算力低于此值 → 内存瓶颈; 高于此值 → 算力瓶颈              │
  └──────────────────────────────────────────────────────────────────────────┘
""")
    print(f"  {'Precision':<12} {'Bytes/tok (Decode)':>19}  {'AI Decode':>10}  "
          f"{'Ideal FLOPS (B=1)':>19}  {'Ideal FLOPS (B=32)':>20}")
    print("  " + "─" * 84)
    ideal_flops = {}
    for prec, bpp in precisions.items():
        w_bytes  = ACTIVE_PARAMS * bpp
        d_bytes  = w_bytes + KV_DECODE_TOTAL    # decode: weights + KV read
        ai_dec   = (2 * ACTIVE_PARAMS) / d_bytes
        ideal_b1  = ai_dec * (MEM_BW_GBS * 1e9) / 1e12
        ideal_b32 = 32 * ai_dec * (MEM_BW_GBS * 1e9) / 1e12
        ideal_flops[prec] = {"ai": ai_dec, "b1": ideal_b1, "b32": ideal_b32,
                              "d_bytes": d_bytes, "w_bytes": w_bytes}
        print(f"  {prec:<12} {d_bytes/1e9:>17.2f} GB  {ai_dec:>10.2f}  "
              f"{ideal_b1:>17.2f} TFLOPS  {ideal_b32:>18.2f} TFLOPS")

    # ── ② Decode 吞吐 ─────────────────────────────────────────────────────────
    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  ② Decode 吞吐 (autoregressive, 逐 token 生成)                          │
  │     瓶颈: 内存带宽 (GEMV, AI≈2)                                         │
  │     公式: tok/s = BW / bytes_per_token  (memory-bound)                  │
  │     含延迟: tok/s = 1 / (t_bw + t_lat)   t_lat={t_lat_ms:.2f} ms/token   │
  └──────────────────────────────────────────────────────────────────────────┘
""")
    print(f"  {'Precision':<12} {'t_BW ms':>9}  {'t_Lat ms':>9}  {'t_Total ms':>11}  "
          f"{'Tok/s (BW only)':>16}  {'Tok/s (+Lat)':>14}  {'Δ':>7}")
    print("  " + "─" * 84)
    for prec, bpp in precisions.items():
        d_bytes   = ideal_flops[prec]["d_bytes"]
        t_bw_ms   = d_bytes / (MEM_BW_GBS * 1e9) * 1e3
        t_tot_ms  = t_bw_ms + t_lat_ms
        tok_bw    = 1e3 / t_bw_ms
        tok_lat   = 1e3 / t_tot_ms
        delta_pct = (tok_bw - tok_lat) / tok_bw * 100
        print(f"  {prec:<12} {t_bw_ms:>9.2f}  {t_lat_ms:>9.2f}  {t_tot_ms:>11.2f}  "
              f"{tok_bw:>16.1f}  {tok_lat:>14.1f}  {delta_pct:>6.1f}%")

    print(f"\n  Batch sweep — FP8, {LATENCY_US:.0f} μs 延迟, context={CONTEXT_LEN}")
    print(f"  {'Batch':>5}  {'t_BW ms':>9}  {'t_Lat(amort) ms':>16}  "
          f"{'t_Total ms':>11}  {'Tok/s total':>12}")
    print("  " + "─" * 60)
    for batch in [1, 4, 16, 64, 128]:
        bw_b   = (ACTIVE_PARAMS * 1.0 + batch * KV_DECODE_TOTAL) / (MEM_BW_GBS * 1e9) * 1e3
        lat_b  = t_lat_ms / batch
        tot_b  = bw_b + lat_b
        toks   = batch / (tot_b * 1e-3)
        print(f"  {batch:>5}  {bw_b:>9.2f}  {lat_b:>16.3f}  {tot_b:>11.2f}  {toks:>12.1f}")

    # ── ③ Prefill 吞吐 ────────────────────────────────────────────────────────
    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  ③ Prefill 吞吐 (prompt 并行处理, TTFT = 首 token 延迟)                 │
  │     瓶颈: 峰值算力 (GEMM, AI∝L)                                         │
  │     公式: TTFT = max(t_bw, t_compute) + t_lat                           │
  │           t_bw     = (weight_bytes + L×KV/tok) / BW                     │
  │           t_compute = 2×Ap×L / Peak_FLOPS                               │
  │     Balance L*: t_bw == t_compute                                        │
  └──────────────────────────────────────────────────────────────────────────┘
""")
    peak_tflops_list = [500, 1000, 2000, 4000]

    # Balance point
    print(f"  Balance point L* (FP8) — prompt tokens 超过此值进入算力瓶颈:")
    print(f"  {'Peak FLOPS':>12}  {'L* (tokens)':>12}  {'Prefill ceil (tok/s)':>22}")
    print("  " + "─" * 52)
    balance = {}
    for pf in peak_tflops_list:
        pf_ops = pf * 1e12
        bw_ops = MEM_BW_GBS * 1e9
        denom  = 2 * ACTIVE_PARAMS * bw_ops - pf_ops * KV_BYTES_PER_TOKEN
        L_star = pf_ops * ACTIVE_PARAMS * 1.0 / denom if denom > 0 else float('inf')
        ceil   = pf_ops / (2 * ACTIVE_PARAMS)
        balance[pf] = (L_star, ceil)
        print(f"  {pf:>9} TF  {L_star:>12.0f}  {ceil:>22.0f}")

    # Throughput sweep (FP8, key prompt lengths)
    w_fp8 = ACTIVE_PARAMS * 1.0
    print()
    for pf in [1000, 2000, 4000]:
        pf_ops = pf * 1e12
        L_star, ceil = balance[pf]
        print(f"  FP8, Peak={pf} TFLOPS (L*≈{L_star:.0f}, ceil≈{ceil:.0f} tok/s):")
        print(f"  {'Prompt L':>9}  {'t_BW ms':>9}  {'t_Cmp ms':>9}  {'TTFT ms':>9}  "
              f"{'Prefill tok/s':>14}  {'Bottleneck':>12}")
        print("  " + "─" * 70)
        for L in [128, 512, 1024, 2048, 4096, 8192, 32768]:
            mem_L  = w_fp8 + L * KV_BYTES_PER_TOKEN
            t_bw   = mem_L / (MEM_BW_GBS * 1e9) * 1e3
            t_cmp  = 2 * ACTIVE_PARAMS * L / pf_ops * 1e3
            ttft   = max(t_bw, t_cmp) + t_lat_ms
            tput   = L / (ttft * 1e-3)
            bn     = "compute" if t_cmp >= t_bw else "memory "
            print(f"  {L:>9}  {t_bw:>9.2f}  {t_cmp:>9.2f}  {ttft:>9.2f}  {tput:>14.0f}  {bn:>12}")
        print()

    # ── 汇总 ──────────────────────────────────────────────────────────────────
    # Use FP8 + 2000 TFLOPS as reference
    r_fp8_ai   = ideal_flops["FP8"]["ai"]
    r_fp8_b1   = ideal_flops["FP8"]["b1"]
    d_bytes_fp8 = ideal_flops["FP8"]["d_bytes"]
    t_bw_d_ms  = d_bytes_fp8 / (MEM_BW_GBS * 1e9) * 1e3
    dec_bw     = 1e3 / t_bw_d_ms
    dec_lat    = 1e3 / (t_bw_d_ms + t_lat_ms)
    pf_ceil_2k = balance[2000][1]
    L_star_2k  = balance[2000][0]

    # ── ④ 4K 上下文 1s 内完成 Prefill — 反推所需算力 ────────────────────────
    #
    # 约束: TTFT(L=4096) ≤ TTFT_target
    # TTFT = max(t_bw, t_cmp) + t_lat
    #      = max(mem_bytes/BW, 2×Ap×L/Peak_FLOPS) + N_txn×lat
    #
    # 由于 t_bw(L=4096, FP8) = (37GB + 0.256GB) / 1024 GB/s = 36.4 ms
    # 而 t_lat = 8.07 ms，t_bw+t_lat = 44.5 ms << 1000 ms
    # 所以约束变为:
    #   t_cmp ≤ TTFT_target - t_lat   (compute-bound 时)
    #   → Peak_FLOPS ≥ 2×Ap×L / (TTFT_target - t_lat)
    #
    # 注: 若 t_cmp < t_bw，则 TTFT = t_bw + t_lat = 44.5 ms (已满足)
    # ──────────────────────────────────────────────────────────────────────────

    TTFT_TARGET_S = 1.0    # 1 秒
    L_4K          = 4096
    w_fp8         = ACTIVE_PARAMS * 1.0
    kv_L4K        = L_4K * KV_BYTES_PER_TOKEN
    mem_L4K       = w_fp8 + kv_L4K
    t_bw_L4K_ms   = mem_L4K / (MEM_BW_GBS * 1e9) * 1e3   # 带宽时间
    t_bw_floor_ms = t_bw_L4K_ms + t_lat_ms               # 物理下限 (无限算力)

    # 反推:  t_cmp = TTFT_target - t_lat (边界: compute bound 刚好满足)
    #        Peak_FLOPS = 2×Ap×L / t_cmp
    t_cmp_budget_s  = TTFT_TARGET_S - t_lat_ms * 1e-3
    required_flops  = 2 * ACTIVE_PARAMS * L_4K / t_cmp_budget_s
    required_tflops = required_flops / 1e12

    # Balance point at L=4096: AI × BW
    ai_L4K         = (2 * ACTIVE_PARAMS * L_4K) / mem_L4K
    balance_L4K_tf = ai_L4K * (MEM_BW_GBS * 1e9) / 1e12

    print(f"""
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  ④ 保证 4K 上下文在 1s 内完成 Prefill — 所需最低算力                   │
  │     约束: TTFT(L=4096, FP8, 1TB/s) ≤ 1000 ms                           │
  └──────────────────────────────────────────────────────────────────────────┘

  参数:
    L              = {L_4K} tokens
    t_bw(L=4096)   = {t_bw_L4K_ms:.2f} ms   (权重 {w_fp8/1e9:.0f}GB + KV {kv_L4K/1e6:.0f}MB) / 1024 GB/s
    t_lat          = {t_lat_ms:.2f} ms   ({N_TXN} 事务 × {LATENCY_US:.0f} μs)
    TTFT 物理下限  = {t_bw_floor_ms:.2f} ms   (即使算力无限，受带宽+延迟限制)

  推导:
    TTFT = max(t_bw, t_cmp) + t_lat ≤ 1000 ms
    → max({t_bw_L4K_ms:.1f}, t_cmp) ≤ {TTFT_TARGET_S*1000 - t_lat_ms:.1f} ms
    → t_cmp ≤ {t_cmp_budget_s*1000:.1f} ms   (compute-bound 边界)
    → Peak_FLOPS ≥ 2 × {ACTIVE_PARAMS/1e9:.0f}B × {L_4K} / {t_cmp_budget_s:.4f}s
                 = {required_flops:.3e} FLOPS
                 = {required_tflops:.1f} TFLOPS   ← 最低算力要求

  结论:
    ┌────────────────────────────────────────────────────────────────────┐
    │  4K 上下文 1s 内完成 Prefill (FP8, 1 TB/s, 4μs 延迟):             │
    │                                                                    │
    │  最低所需算力  ≥  {required_tflops:>8.1f} TFLOPS                           │
    │  (低于此值则计算本身超过 1s budget)                                │
    │                                                                    │
    │  TTFT 物理下限  =  {t_bw_floor_ms:>8.2f} ms  (带宽+延迟，算力无限时)    │
    │  balance point  = {balance_L4K_tf:>8.1f} TFLOPS (AI×BW, 此时 t_bw=t_cmp)  │
    │                                                                    │
    │  ▎任何 >{required_tflops:.0f} TFLOPS 的芯片均可在 1s 内完成 4K Prefill   │
    │  ▎{t_bw_floor_ms:.1f} ms 是绝对下限，再多算力也无法突破               │
    └────────────────────────────────────────────────────────────────────┘
""")

    # 不同 TTFT 目标对应的所需算力
    print(f"  TTFT 目标 vs 所需最低算力 (FP8, L=4096, 1 TB/s, {LATENCY_US:.0f}μs 延迟):")
    print(f"  {'TTFT目标':>10}  {'t_cmp budget':>14}  {'所需算力':>14}  {'当前主流芯片是否满足':>22}")
    print("  " + "─" * 66)
    ref_chips = [(100, "H100~"), (500, "H100×4~"), (2000, "H100×16~"), (8000, "H100×64~")]
    for ttft_ms in [50, 100, 200, 500, 1000, 2000, 5000]:
        t_budget_s = (ttft_ms - t_lat_ms) * 1e-3
        if t_budget_s <= 0:
            req = float('inf')
            note = "不可能(延迟本身>{:.0f}ms)".format(t_lat_ms)
        elif ttft_ms < t_bw_floor_ms:
            req = float('inf')
            note = f"不可能(带宽下限={t_bw_floor_ms:.0f}ms)"
        else:
            req = 2 * ACTIVE_PARAMS * L_4K / t_budget_s / 1e12
            if   req <= 100:  note = "单芯片可行"
            elif req <= 500:  note = "~4-8 芯片"
            elif req <= 2000: note = "~16-32 芯片"
            elif req <= 8000: note = "~64-128 芯片"
            else:             note = f"{req/1e3:.0f} PFLOPS+"
        if req == float('inf'):
            print(f"  {ttft_ms:>8} ms  {'—':>14}  {'∞':>14}  {note}")
        else:
            print(f"  {ttft_ms:>8} ms  {(ttft_ms-t_lat_ms):>12.1f} ms  {req:>12.1f} TF  {note}")

    print()

    print(f"""{"=" * 80}
  最终答案汇总 — DeepSeek R1, 1 TB/s BW, FP8, context=4096, 延迟={LATENCY_US:.0f}μs
{"=" * 80}

  ┌─────────────────────────────────────────────────────────────────────────┐
  │  问题          │ 答案                                                   │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  算力理想值    │  batch=1  →  ~{r_fp8_b1:.1f} TFLOPS  (访存计算平衡点)        │
  │  (Decode)      │  batch=32 →  ~{32*r_fp8_ai*(MEM_BW_GBS*1e9)/1e12:.1f} TFLOPS                           │
  │                │  batch=128→  ~{128*r_fp8_ai*(MEM_BW_GBS*1e9)/1e12:.1f} TFLOPS                          │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  Decode 吞吐   │  纯带宽上限: {dec_bw:.0f} tok/s  (batch=1, memory-bound)   │
  │                │  含4μs延迟: {dec_lat:.0f} tok/s  (↓{(dec_bw-dec_lat)/dec_bw*100:.0f}%)                      │
  │                │  batch=32 : ~{32/(((ACTIVE_PARAMS*1.0+32*KV_DECODE_TOTAL)/(MEM_BW_GBS*1e9))*1e3/1e3 + t_lat_ms/32/1e3):.0f} tok/s  (延迟摊薄后)              │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  Prefill 吞吐  │  2000 TFLOPS peak, L=4096:  ~{4096/((max((w_fp8+4096*KV_BYTES_PER_TOKEN)/(MEM_BW_GBS*1e9),(2*ACTIVE_PARAMS*4096)/(2000*1e12))+ t_lat_ms*1e-3)):.0f} tok/s        │
  │  (GEMM,        │  2000 TFLOPS peak, L=8192:  ~{8192/((max((w_fp8+8192*KV_BYTES_PER_TOKEN)/(MEM_BW_GBS*1e9),(2*ACTIVE_PARAMS*8192)/(2000*1e12)))+ t_lat_ms*1e-3):.0f} tok/s        │
  │  compute-bound │  compute 上限 (L>>L*): {pf_ceil_2k:.0f} tok/s              │
  │  for L>{L_star_2k:.0f})  │  balance point L* ≈ {L_star_2k:.0f} tokens              │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  核心结论      │  Decode: 内存瓶颈, 提高带宽最有效                      │
  │                │  Prefill: 算力瓶颈(长prompt), 提高TFLOPS最有效         │
  │                │  Prefill 比 Decode 快 ~{pf_ceil_2k/dec_bw:.0f}× (2000 TFLOPS)               │
  └─────────────────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    print("\nConstraint Solver Usage Examples\n")
    
    # example1_basic_calculation()
    # example2_balanced_config()
    # example3_full_constraints()
    # example4_sweep_analysis()
    # example5_deepseek_r1_inference()
    # example6_deepseek_r1_prefill()
    example7_summary()
    
    print("=" * 60)
    print("All examples completed!")
    print("=" * 60)

