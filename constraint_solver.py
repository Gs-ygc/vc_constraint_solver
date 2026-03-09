#!/usr/bin/env python3
"""
约束关系求解器
用于求解硬件设计中的性能参数约束关系

约束条件（所有计算以1GHz为基准）:
1. memBW = MBW (访存带宽)
2. TC_TFLOPS = 2[mma is 2op] * matrixM * matrixN * redDim * 10^-3 TOPS (CUTE性能)
3. TC_TFLOPC = matrixM * matrixN * redDim (计算时间/周期数)
4. (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC (访存时间和计算时间匹配)
5. ML = tensorM * tensorK * tensorN / TC_TFLOPC (计算延迟)
6. PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops (向量延迟，macro_ops是宏指令需要消耗的op数)
7. ML = PL (向量时间和矩阵时间匹配，从该约束推导VPU_TFLOPC)

注意：
- TC_TFLOPC和VPU_TFLOPC都是计算时间/周期数，不是性能指标
- TC_TFLOPS是性能指标（TOPS），VPU_TFLOPS也是性能指标（TFLOP/s）
"""

import numpy as np
import sympy as sp
from sympy import symbols, Eq, solve, simplify
from typing import Dict, Optional, Tuple
import argparse


class ConstraintSolver:
    """约束关系求解器"""
    
    def __init__(self):
        # 定义所有符号变量
        self.memBW = symbols('memBW', real=True, positive=True)
        self.MBW = symbols('MBW', real=True, positive=True)
        
        self.matrixM = symbols('matrixM', real=True, positive=True)
        self.matrixN = symbols('matrixN', real=True, positive=True)
        self.redDim = symbols('redDim', real=True, positive=True)
        
        self.tensorM = symbols('tensorM', real=True, positive=True)
        self.tensorK = symbols('tensorK', real=True, positive=True)
        self.tensorN = symbols('tensorN', real=True, positive=True)
        
        self.ML = symbols('ML', real=True, positive=True)
        self.PL = symbols('PL', real=True, positive=True)
        self.VPU_TFLOPC = symbols('VPU_TFLOPC', real=True, positive=True)
        self.TC_TFLOPC = symbols('TC_TFLOPC', real=True, positive=True)
        self.macro_ops = symbols('macro_ops', real=True, positive=True)  # 宏指令需要消耗的op数
        
    def derive_constraints(self) -> Dict[str, sp.Basic]:
        """
        推导约束关系
        返回约束方程的字典
        """
        constraints = {}
        
        # 约束1: memBW = MBW
        constraints['C1'] = Eq(self.memBW, self.MBW)
        
        # 约束2: TC_TFLOPS = 2 * matrixM * matrixN * redDim * 10^-3 TOPS
        # 这不是约束，而是性能指标，可以用于验证
        
        # 约束3: TC_TFLOPC = matrixM * matrixN * redDim (计算时间/周期数)
        # 这不是约束，而是定义
        
        # 约束4: (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC
        # 访存时间 = 计算时间
        constraints['C4'] = Eq(
            (self.tensorM + self.tensorK + self.tensorN) / self.memBW,
            (self.tensorM * self.tensorK * self.tensorN) / self.TC_TFLOPC
        )
        
        # 约束5: ML = tensorM * tensorK * tensorN / TC_TFLOPC
        constraints['C5'] = Eq(
            self.ML,
            (self.tensorM * self.tensorK * self.tensorN) / self.TC_TFLOPC
        )
        
        # 约束6: PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
        # 注意：VPU_TFLOPC是计算时间/周期数，不是性能指标
        # macro_ops是宏指令需要消耗的op数（如softmax需要10op）
        constraints['C6'] = Eq(
            self.PL,
            (self.tensorM * self.tensorN / self.VPU_TFLOPC) * self.macro_ops
        )
        
        # 约束7: ML = PL (向量时间和矩阵时间匹配)
        # 从该约束可以推导：VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
        # 注意：VPU_TFLOPC是计算时间/周期数，不是性能指标
        constraints['C7'] = Eq(self.ML, self.PL)
        
        return constraints
    
    def calculate_tc_tflopc(self,
                            matrixM: float,
                            matrixN: float,
                            redDim: float) -> float:
        """
        计算TC_TFLOPC（计算时间/周期数）
        
        参数:
            matrixM, matrixN, redDim: 矩阵维度
            
        返回:
            TC_TFLOPC (周期数)
            
        说明:
            TC_TFLOPC = matrixM * matrixN * redDim
            这是计算时间，不是性能指标
        """
        TC_TFLOPC = matrixM * matrixN * redDim
        return float(TC_TFLOPC)
    
    def calculate_tc_tflops(self,
                            matrixM: float,
                            matrixN: float,
                            redDim: float,
                            frequency_ghz: float = 1.0) -> float:
        """
        计算TC_TFLOPS（CUTE性能，TOPS单位）
        
        参数:
            matrixM, matrixN, redDim: 矩阵维度
            frequency_ghz: 频率（GHz），默认1.0
            
        返回:
            TC_TFLOPS (TOPS)
            
        说明:
            TC_TFLOPC = matrixM * matrixN * redDim (周期数)
            在给定频率下，每秒可以执行的操作数：
            TC_TFLOPS = frequency_ghz * 10^9 cycles/s * matrixM * matrixN * redDim ops/cycle * 2 FLOPs/op / 10^12
                     = frequency_ghz * 2 * matrixM * matrixN * redDim * 10^-3 TOPS
        """
        TC_TFLOPS = frequency_ghz * 2 * matrixM * matrixN * redDim * 1e-3
        return float(TC_TFLOPS)
    
    def calculate_cute_tops(self,
                            matrixM: float,
                            matrixN: float,
                            redDim: float,
                            frequency_ghz: float = 1.0) -> float:
        """
        计算CUTE性能（TOPS）- CUTE就是TC(Tensor Core)
        
        参数:
            matrixM, matrixN, redDim: 矩阵维度
            frequency_ghz: 频率（GHz），默认1.0
            
        返回:
            CUTE性能 (TOPS)
            
        说明:
            CUTE就是TC，所以CUTE性能等同于TC性能
            TC_TFLOPS = frequency_ghz * 2 * matrixM * matrixN * redDim * 10^-3 TOPS
        """
        return self.calculate_tc_tflops(matrixM, matrixN, redDim, frequency_ghz)
    
    def calculate_tc_ops(self,
                        TC_TFLOPC: float,
                        frequency_ghz: float = 1.0) -> float:
        """
        计算TC_OPS（每秒操作数）
        
        参数:
            TC_TFLOPC: TC计算时间/周期数
            frequency_ghz: 频率（GHz），默认1.0
            
        返回:
            TC_OPS (ops/s)
            
        说明:
            TC_OPS = frequency_ghz * 10^9 cycles/s * TC_TFLOPC ops/cycle
                   = frequency_ghz * 10^9 * TC_TFLOPC ops/s
        """
        TC_OPS = 2 * frequency_ghz * 1e9 * TC_TFLOPC
        return float(TC_OPS)
    
    def calculate_vpu_ops(self,
                         VPU_TFLOPC: float,
                         frequency_ghz: float = 1.0) -> float:
        """
        计算VPU_OPS（每秒操作数）
        
        参数:
            VPU_TFLOPC: VPU计算时间/周期数
            frequency_ghz: 频率（GHz），默认1.0
            
        返回:
            VPU_OPS (ops/s)
            
        说明:
            VPU_OPS = frequency_ghz * 10^9 cycles/s * VPU_TFLOPC ops/cycle
                    = frequency_ghz * 10^9 * VPU_TFLOPC ops/s
        """
        VPU_OPS = frequency_ghz * 1e9 * VPU_TFLOPC
        return float(VPU_OPS)
    
    def solve_for_vpu_tflopc(self, 
                            tensorM: float,
                            tensorK: float, 
                            tensorN: float,
                            TC_TFLOPC: Optional[float] = None,
                            matrixM: Optional[float] = None,
                            matrixN: Optional[float] = None,
                            redDim: Optional[float] = None,
                            macro_ops: float = 10.0) -> float:
        """
        从约束7（ML=PL）推导VPU_TFLOPC
        
        参数:
            tensorM, tensorK, tensorN: 张量维度（寄存器大小）
            TC_TFLOPC: TC计算时间/周期数（可选）
            matrixM, matrixN, redDim: 矩阵维度（运算单元尺寸，可选）
            macro_ops: 宏指令需要消耗的op数（默认10，如softmax需要10op）
            
        返回:
            VPU_TFLOPC值
            
        说明:
            TC_TFLOPC = matrixM * matrixN * redDim（计算时间/周期数）
            
            从约束7（ML=PL）推导:
                ML = tensorM * tensorK * tensorN / TC_TFLOPC
                PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
                ML = PL 意味着: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
            
            注意：VPU_TFLOPC是计算时间/周期数，不是性能指标（TFLOP/s）
        """
        # 优先使用matrixM/N/redDim计算TC_TFLOPC
        if matrixM is not None and matrixN is not None and redDim is not None:
            TC_TFLOPC = self.calculate_tc_tflopc(matrixM, matrixN, redDim)
        elif TC_TFLOPC is None:
            raise ValueError("必须提供matrixM/matrixN/redDim或TC_TFLOPC")
        
        # 从约束7（ML=PL）推导VPU_TFLOPC
        # ML = tensorM * tensorK * tensorN / TC_TFLOPC
        # PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
        # ML = PL 意味着: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
        VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK 
        
        return float(VPU_TFLOPC)
    
    def solve_for_vpu_tflopc_from_ml_equals_pl(self,
                                               tensorM: float,
                                               tensorK: float,
                                               tensorN: float,
                                               matrixM: float,
                                               matrixN: float,
                                               redDim: float,
                                               macro_ops: float = 10.0) -> float:
        """
        从ML = PL约束推导VPU_TFLOPC（向后兼容的包装函数）
        
        参数:
            tensorM, tensorK, tensorN: 张量维度（寄存器大小）
            matrixM, matrixN, redDim: 矩阵维度（运算单元尺寸）
            macro_ops: 宏指令需要消耗的op数（默认10，如softmax需要10op）
            
        返回:
            VPU_TFLOPC值
            
        说明:
            从约束7（ML=PL）推导: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
        """
        return self.solve_for_vpu_tflopc(
            tensorM, tensorK, tensorN,
            matrixM=matrixM, matrixN=matrixN, redDim=redDim,
            macro_ops=macro_ops
        )
    
    def solve_for_memory_bandwidth(self,
                                   tensorM: float,
                                   tensorK: float,
                                   tensorN: float,
                                   TC_TFLOPC: float) -> float:
        """
        根据约束4求解访存带宽
        
        参数:
            tensorM, tensorK, tensorN: 张量维度
            TC_TFLOPC: TC计算时间/周期数
            
        返回:
            memBW (GB/s, 假设1GHz)
        """
        # 约束4: (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC
        # 因此: memBW = (tensorM + tensorK + tensorN) * TC_TFLOPC / (tensorM * tensorK * tensorN)
        memory_data = tensorM + tensorK + tensorN  # 访存数据量
        compute_ops = tensorM * tensorK * tensorN  # 计算操作数
        
        memBW = (memory_data * TC_TFLOPC) / compute_ops
        return float(memBW)
    
    def solve_balanced_config(self,
                             tensorM: float,
                             tensorK: float,
                             tensorN: float,
                             TC_TFLOPC: float,
                             memBW: Optional[float] = None,
                             macro_ops: float = 10.0) -> Dict[str, float]:
        """
        求解平衡配置，使得ML = PL
        
        参数:
            tensorM, tensorK, tensorN: 张量维度
            TC_TFLOPC: Tensor Core性能
            memBW: 访存带宽（可选，如果不提供则从约束3推导）
            macro_ops: 宏指令需要消耗的op数（默认10，如softmax需要10op）
            
        返回:
            包含所有参数的字典
        """
        results = {}
        
        # 计算VPU_TFLOPC
        VPU_TFLOPC = self.solve_for_vpu_tflopc(tensorM, tensorK, tensorN, TC_TFLOPC, macro_ops=macro_ops)
        results['VPU_TFLOPC'] = VPU_TFLOPC
        
        # 从约束6 (ML = PL) 和约束4, 5推导
        # ML = tensorM * tensorK * tensorN / (matrixM * matrixN * redDim)
        # PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
        # ML = PL 意味着:
        # tensorM * tensorK * tensorN / (matrixM * matrixN * redDim) = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
        # 因此: matrixM * matrixN * redDim = tensorM * tensorK * tensorN * VPU_TFLOPC / (tensorM * tensorN * macro_ops)
        #      = tensorK * VPU_TFLOPC / macro_ops
        
        compute_time = (tensorK * VPU_TFLOPC) / macro_ops
        results['matrixM*matrixN*redDim'] = compute_time
        
        # 从约束3推导memBW（如果未提供）
        if memBW is None:
            memBW = self.solve_for_memory_bandwidth(
                tensorM, tensorK, tensorN, 
                compute_time, 1, 1  # 这里需要知道matrixM, matrixN, redDim的具体值
            )
        results['memBW'] = memBW
        
        # 计算CUTE性能
        # 需要知道matrixM, matrixN, redDim的具体值才能计算
        # 这里我们假设它们满足 compute_time = matrixM * matrixN * redDim
        # 可以设置一个合理的分解
        # 例如: matrixM = sqrt(compute_time), matrixN = sqrt(compute_time), redDim = 1
        # 或者使用其他分解方式
        
        # 为了更实际，我们假设 redDim 是固定的，然后求解 matrixM 和 matrixN
        # 但这里我们只返回乘积
        
        results['tensorM'] = tensorM
        results['tensorK'] = tensorK
        results['tensorN'] = tensorN
        results['TC_TFLOPC'] = TC_TFLOPC
        
        # 计算延迟
        ML = (tensorM * tensorK * tensorN) / compute_time
        PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
        results['ML'] = ML
        results['PL'] = PL
        
        # 验证ML == PL
        results['ML_equals_PL'] = abs(ML - PL) < 1e-10
        
        return results
    
    def derive_matrix_dims_from_tensor(self,
                                       tensorM: float,
                                       tensorK: float,
                                       tensorN: float,
                                       memBW: float,
                                       matrix_ratio: Optional[float] = None,
                                       redDim: Optional[float] = None) -> Dict[str, float]:
        """
        根据tensor维度和memBW推导矩阵运算单元尺寸
        
        参数:
            tensorM, tensorK, tensorN: 张量维度（寄存器大小）
            memBW: 访存带宽
            matrix_ratio: matrixM与tensorM的比例，如果None则从约束3推导
            redDim: redDim的值，如果None则设为1
            
        返回:
            包含matrixM, matrixN, redDim的字典
            
        说明:
            从约束4: (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC
            因此: TC_TFLOPC = (tensorM * tensorK * tensorN) * memBW / (tensorM + tensorK + tensorN)
            如果matrix_ratio给定，假设matrixM = tensorM / matrix_ratio
        """
        # 从约束4计算需要的TC_TFLOPC（计算时间）
        memory_data = tensorM + tensorK + tensorN
        compute_ops = tensorM * tensorK * tensorN
        required_compute_time = compute_ops * memBW / memory_data
        
        if redDim is None:
            redDim = 1.0
        
        if matrix_ratio is None:
            # 从约束3推导：假设matrixM = matrixN，求解matrixM
            # matrixM * matrixN * redDim = required_compute_time
            # 如果matrixM = matrixN，则 matrixM^2 * redDim = required_compute_time
            # matrixM = sqrt(required_compute_time / redDim)
            matrixM = (required_compute_time / redDim) ** 0.5
            matrixN = matrixM
        else:
            # 使用给定的比例
            matrixM = tensorM / matrix_ratio
            # matrixM * matrixN * redDim = required_compute_time
            # matrixN = required_compute_time / (matrixM * redDim)
            matrixN = required_compute_time / (matrixM * redDim)
        
        return {
            'matrixM': float(matrixM),
            'matrixN': float(matrixN),
            'redDim': float(redDim),
            'compute_time': float(required_compute_time)
        }
    
    def solve_with_matrix_dims(self,
                               tensorM: float,
                               tensorK: float,
                               tensorN: float,
                               TC_TFLOPC: Optional[float] = None,
                               matrixM: Optional[float] = None,
                               matrixN: Optional[float] = None,
                               redDim: Optional[float] = None,
                               memBW: Optional[float] = None,
                               frequency_ghz: float = 1.0,
                               tc_input_dtype: str = "FP8",
                               tc_output_dtype: str = "FP16",
                               vpu_dtype: str = "FP16",
                               macro_ops: float = 10.0) -> Dict[str, float]:
        """
        在给定矩阵维度的情况下求解约束
        
        参数:
            tensorM, tensorK, tensorN: 张量维度
            TC_TFLOPC: TC计算时间/周期数（可选，如果提供matrixM/N/redDim会自动计算）
            matrixM, matrixN, redDim: 矩阵维度（可选）
            memBW: 访存带宽（可选）
            frequency_ghz: 频率（GHz），默认1.0，用于计算TC_TOPS性能指标
            tc_input_dtype: TC输入数据类型，默认"FP8"
            tc_output_dtype: TC输出数据类型，默认"FP16"
            vpu_dtype: VPU数据类型，默认"FP16"
            macro_ops: 宏指令需要消耗的op数（默认10，如softmax需要10op）
            
        返回:
            包含所有参数的字典
        """
        results = {}
        results['tensorM'] = tensorM
        results['tensorK'] = tensorK
        results['tensorN'] = tensorN
        
        # 如果提供了矩阵维度，从矩阵维度计算TC_TFLOPC
        if matrixM is not None and matrixN is not None and redDim is not None:
            if TC_TFLOPC is None:
                # 从矩阵维度计算TC_TFLOPC（计算时间/周期数）
                TC_TFLOPC = self.calculate_tc_tflopc(matrixM, matrixN, redDim)
                results['TC_TFLOPC_calculated'] = True
            else:
                results['TC_TFLOPC_calculated'] = False
            
            results['matrixM'] = matrixM
            results['matrixN'] = matrixN
            results['redDim'] = redDim
        
        # 如果没有提供TC_TFLOPC且没有矩阵维度，报错
        if TC_TFLOPC is None:
            raise ValueError("必须提供TC_TFLOPC或matrixM/matrixN/redDim")
        
        results['TC_TFLOPC'] = TC_TFLOPC
        
        # 如果提供了矩阵维度，从ML = PL约束推导VPU_TFLOPC（确保ML = PL）
        if matrixM is not None and matrixN is not None and redDim is not None:
            # 从约束7（ML=PL）推导VPU_TFLOPC
            VPU_TFLOPC = self.solve_for_vpu_tflopc(
                tensorM, tensorK, tensorN, 
                matrixM=matrixM, matrixN=matrixN, redDim=redDim,
                macro_ops=macro_ops
            )
            results['VPU_TFLOPC'] = VPU_TFLOPC
            
            # TC_TFLOPC就是计算时间
            TC_TFLOPC_value = TC_TFLOPC
            results['compute_time'] = TC_TFLOPC_value
            
            # 计算TC性能 (TOPS) - 统一使用TC_TOPS
            TC_OPS = self.calculate_tc_ops(TC_TFLOPC_value, frequency_ghz)
            TC_TOPS = TC_OPS / 1e12  # 转换为TOPS
            results['TC_OPS'] = TC_OPS
            results['TC_TOPS'] = TC_TOPS
            results['frequency_ghz'] = frequency_ghz
            results['tc_input_dtype'] = tc_input_dtype
            results['tc_output_dtype'] = tc_output_dtype
            
            # 计算VPU性能
            VPU_OPS = self.calculate_vpu_ops(VPU_TFLOPC, frequency_ghz)
            VPU_GOPS = VPU_OPS / 1e9  # 转换为GOPS
            results['VPU_OPS'] = VPU_OPS
            results['VPU_GOPS'] = VPU_GOPS
            results['vpu_dtype'] = vpu_dtype
            
            # 计算ML和PL（现在应该相等）
            ML = (tensorM * tensorK * tensorN) / TC_TFLOPC_value
            PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
            results['ML'] = ML
            results['PL'] = PL
            results['ML_equals_PL'] = abs(ML - PL) < 1e-10
            
            
            # 从约束4计算memBW（如果未提供）
            # 约束4: (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC
            if memBW is None:
                memBW = (tensorM + tensorK + tensorN) * TC_TFLOPC_value / (tensorM * tensorK * tensorN)
            results['memBW'] = memBW
            
            # 验证约束4
            memory_time = (tensorM + tensorK + tensorN) / memBW
            compute_time_from_constraint = (tensorM * tensorK * tensorN) / TC_TFLOPC_value
            results['memory_time'] = memory_time
            results['compute_time_from_constraint'] = compute_time_from_constraint
            results['memory_time_equals_compute_time'] = abs(memory_time - compute_time_from_constraint) < 1e-10
            
        elif memBW is not None:
            # 如果没有矩阵维度但有memBW，从约束4推导TC_TFLOPC
            # 约束4: (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC
            # 因此: TC_TFLOPC = (tensorM * tensorK * tensorN) * memBW / (tensorM + tensorK + tensorN)
            memory_data = tensorM + tensorK + tensorN
            compute_ops = tensorM * tensorK * tensorN
            TC_TFLOPC = (compute_ops * memBW) / memory_data
            results['TC_TFLOPC'] = TC_TFLOPC
            results['TC_TFLOPC_calculated'] = True
            
            # 从约束7（ML=PL）推导VPU_TFLOPC
            VPU_TFLOPC = self.solve_for_vpu_tflopc(tensorM, tensorK, tensorN, TC_TFLOPC, macro_ops=macro_ops)
            results['VPU_TFLOPC'] = VPU_TFLOPC
            
            results['compute_time'] = TC_TFLOPC
            results['memBW'] = memBW
            
            # 计算TC和VPU性能
            TC_OPS = self.calculate_tc_ops(TC_TFLOPC, frequency_ghz)
            TC_TOPS = TC_OPS / 1e12
            VPU_OPS = self.calculate_vpu_ops(VPU_TFLOPC, frequency_ghz)
            VPU_GOPS = VPU_OPS / 1e9
            results['TC_OPS'] = TC_OPS
            results['TC_TOPS'] = TC_TOPS
            results['VPU_OPS'] = VPU_OPS
            results['VPU_GOPS'] = VPU_GOPS
            results['frequency_ghz'] = frequency_ghz
            results['tc_input_dtype'] = tc_input_dtype
            results['tc_output_dtype'] = tc_output_dtype
            results['vpu_dtype'] = vpu_dtype
            
            # 计算ML和PL，并求解使ML=PL的条件
            ML = (tensorM * tensorK * tensorN) / TC_TFLOPC
            PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
            results['ML'] = ML
            results['PL'] = PL
            
            # 如果ML != PL，计算需要调整的参数
            if abs(ML - PL) > 1e-10:
                # 从ML = PL推导: TC_TFLOPC = tensorM * tensorK * tensorN / PL
                # 其中 PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
                required_TC_TFLOPC = (tensorM * tensorK * tensorN) / PL
                results['required_TC_TFLOPC_for_balance'] = required_TC_TFLOPC
                # 从约束4推导需要的memBW
                required_memBW = (memory_data * required_TC_TFLOPC) / compute_ops
                results['required_memBW_for_balance'] = required_memBW
                results['ML_equals_PL'] = False
            else:
                results['ML_equals_PL'] = True
        
        return results
    
    def print_constraints(self):
        """打印所有约束关系"""
        constraints = self.derive_constraints()
        
        print("=" * 60)
        print("约束关系（所有计算以1GHz为基准）")
        print("=" * 60)
        print()
        
        print("约束1: memBW = MBW")
        print(f"  {constraints['C1']}")
        print()
        
        print("约束2: TC_TFLOPS = frequency * 2 * matrixM * matrixN * redDim * 10^-3 TOPS")
        print("  TC_TFLOPS = frequency_ghz * 2 * matrixM * matrixN * redDim * 10^-3 TOPS")
        print("  注意: 在1GHz下，TC_TFLOPS = 2 * matrixM * matrixN * redDim * 10^-3 TOPS")
        print("  (性能指标，用于验证)")
        print()
        
        print("约束3: TC_TFLOPC = matrixM * matrixN * redDim (计算时间/周期数)")
        print("  说明: TC_TFLOPC是计算时间，不是性能指标")
        print()
        
        print("约束4: 访存时间 = 计算时间 (memBW与矩阵运算单元的约束关系)")
        print(f"  (tensorM + tensorK + tensorN) / memBW = (tensorM * tensorK * tensorN) / TC_TFLOPC")
        print(f"  {constraints['C4']}")
        print(f"  说明:")
        print(f"    - tensorM/tensorK/tensorN: 寄存器大小（数据维度）")
        print(f"    - TC_TFLOPC: 计算时间/周期数 = matrixM * matrixN * redDim")
        print(f"    - memBW: 访存带宽，与TC_TFLOPC共同决定计算时间")
        print(f"    - 此约束确保访存和计算时间匹配，避免瓶颈")
        print()
        
        print("约束5: 计算延迟")
        print(f"  ML = tensorM * tensorK * tensorN / TC_TFLOPC")
        print(f"  {constraints['C5']}")
        print()
        
        print("约束6: 向量延迟")
        print(f"  PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops")
        print(f"  {constraints['C6']}")
        print(f"  注意: VPU_TFLOPC是计算时间/周期数，不是性能指标")
        print(f"        macro_ops是宏指令需要消耗的op数（如softmax需要10op）")
        print()
        
        print("约束7: 向量时间和矩阵时间匹配")
        print(f"  ML = PL")
        print(f"  {constraints['C7']}")
        print(f"  从该约束可以推导: VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK")
        print(f"  注意: VPU_TFLOPC是计算时间/周期数，不是性能指标（TFLOP/s）")
        print()
        
        print("=" * 60)
        print()


def main():
    parser = argparse.ArgumentParser(
        description="约束关系求解器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--show-constraints',
        action='store_true',
        help='显示所有约束关系'
    )
    
    parser.add_argument(
        '--tensorM',
        type=float,
        help='tensorM维度'
    )
    
    parser.add_argument(
        '--tensorK',
        type=float,
        help='tensorK维度'
    )
    
    parser.add_argument(
        '--tensorN',
        type=float,
        help='tensorN维度'
    )
    
    parser.add_argument(
        '--TC-TFLOPC',
        type=float,
        dest='TC_TFLOPC',
        help='Tensor Core性能 (TFLOP/s)'
    )
    
    parser.add_argument(
        '--matrixM',
        type=float,
        help='matrixM维度'
    )
    
    parser.add_argument(
        '--matrixN',
        type=float,
        help='matrixN维度'
    )
    
    parser.add_argument(
        '--redDim',
        type=float,
        help='redDim维度'
    )
    
    parser.add_argument(
        '--memBW',
        type=float,
        help='访存带宽 (GB/s @ 1GHz)'
    )
    
    parser.add_argument(
        '--frequency',
        type=float,
        default=1.0,
        help='频率 (GHz)，默认1.0'
    )
    
    parser.add_argument(
        '--macro-ops',
        type=float,
        default=10.0,
        dest='macro_ops',
        help='宏指令需要消耗的op数（默认10，如softmax需要10op）'
    )
    
    args = parser.parse_args()
    
    solver = ConstraintSolver()
    
    if args.show_constraints:
        solver.print_constraints()
    
    # 需要提供tensor维度，以及TC_TFLOPC或matrixM/N/redDim
    has_tensor_dims = args.tensorM and args.tensorK and args.tensorN
    has_tc_tflopc = args.TC_TFLOPC is not None
    has_matrix_dims = args.matrixM and args.matrixN and args.redDim
    
    if has_tensor_dims and (has_tc_tflopc or has_matrix_dims):
        print("\n" + "=" * 60)
        print("求解约束关系")
        print("=" * 60)
        print()
        
        results = solver.solve_with_matrix_dims(
            tensorM=args.tensorM,
            tensorK=args.tensorK,
            tensorN=args.tensorN,
            TC_TFLOPC=args.TC_TFLOPC,
            matrixM=args.matrixM,
            matrixN=args.matrixN,
            redDim=args.redDim,
            memBW=args.memBW,
            frequency_ghz=args.frequency,
            macro_ops=args.macro_ops
        )
        
        print("输入参数:")
        print(f"  tensorM = {args.tensorM}")
        print(f"  tensorK = {args.tensorK}")
        print(f"  tensorN = {args.tensorN}")
        if args.matrixM:
            print(f"  matrixM = {args.matrixM}")
        if args.matrixN:
            print(f"  matrixN = {args.matrixN}")
        if args.redDim:
            print(f"  redDim = {args.redDim}")
        if args.TC_TFLOPC:
            print(f"  TC_TFLOPC = {args.TC_TFLOPC} (周期数)")
        print(f"  frequency = {args.frequency} GHz")
        if args.memBW:
            print(f"  memBW = {args.memBW} GB/s")
        print(f"  macro_ops = {args.macro_ops} (宏指令op数)")
        print()
        
        print("计算结果:")
        if results.get('TC_TFLOPC_calculated', False):
            print(f"  TC_TFLOPC (计算值) = {results['TC_TFLOPC']:.6f} (周期数)")
            print(f"    公式: TC_TFLOPC = matrixM * matrixN * redDim")
        elif args.TC_TFLOPC:
            print(f"  TC_TFLOPC = {results['TC_TFLOPC']:.6f} (周期数)")
        print(f"  VPU_TFLOPC = {results['VPU_TFLOPC']:.6f} (周期数)")
        
        # 显示OPS（每秒操作数）
        if 'TC_OPS' in results and 'VPU_OPS' in results:
            TC_OPS = results['TC_OPS']
            VPU_OPS = results['VPU_OPS']
            TC_TOPS = TC_OPS / 1e12
            VPU_GOPS = VPU_OPS / 1e9
            print(f"  TC_OPS = {TC_OPS:.2e} ops/s = {TC_TOPS:.6f} TOPS")
            print(f"  VPU_OPS = {VPU_OPS:.2e} ops/s = {VPU_GOPS:.6f} GOPS")
        
        if 'ML' in results:
            print(f"  ML (计算延迟) = {results['ML']:.6f}")
            print(f"  PL (向量延迟) = {results['PL']:.6f}")
            if 'ML_equals_PL' in results:
                status = "✓" if results['ML_equals_PL'] else "✗"
                print(f"  ML = PL: {status}")
        
        if 'memBW' in results:
            print(f"  memBW = {results['memBW']:.6f} GB/s")
        
        if 'compute_time' in results:
            print(f"  计算时间 (matrixM*matrixN*redDim) = {results['compute_time']:.6f} 周期")
        
        
        if 'memory_time_equals_compute_time' in results:
            status = "✓" if results['memory_time_equals_compute_time'] else "✗"
            print(f"  访存时间 = 计算时间: {status}")
        
        if 'required_compute_time_for_balance' in results:
            print()
            print("平衡配置建议:")
            print(f"  需要计算时间 = {results['required_compute_time_for_balance']:.6f} 周期")
            print(f"  需要memBW = {results['required_memBW_for_balance']:.6f} GB/s")
        
        print()
    else:
        if not args.show_constraints:
            print("请提供参数或使用 --show-constraints 查看约束关系")
            print("\n使用示例:")
            print("  python constraint_solver.py --show-constraints")
            print("  # 方式1: 提供TC_TFLOPC")
            print("  python constraint_solver.py --tensorM 1024 --tensorK 1024 --tensorN 2048 --TC-TFLOPC 1000")
            print("  # 方式2: 提供matrixM/N/redDim，自动计算TC_TFLOPC")
            print("  python constraint_solver.py --tensorM 1024 --tensorK 1024 --tensorN 2048 --matrixM 4 --matrixN 4 --redDim 32")
            print("  python constraint_solver.py --tensorM 1024 --tensorK 1024 --tensorN 2048 --matrixM 4 --matrixN 4 --redDim 32 --memBW 100")


if __name__ == "__main__":
    main()

