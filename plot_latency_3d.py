#!/usr/bin/env python3
"""
单独生成总延迟3D图
展示TC_TOPS、VPU_GOPS与总延迟(max(ML, PL))的关系
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_latency_3d_tc_vpu():
    """
    3D图展示TC_TOPS、VPU_GOPS与延迟的关系
    固定tensorK等参数，只变化matrixM和matrixN来改变TC_TOPS
    X轴: TC_TOPS (Matrix算力)
    Y轴: VPU_GOPS (向量算力)
    Z轴: ML延迟、PL延迟、max(ML, PL)总延迟
    """
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorK = 128  # 固定tensorK
    tensorN = 128
    redDim = 32  # 固定redDim
    
    # 扫描matrixM和matrixN来改变TC_TOPS - 使用更合理的范围
    matrixM_values = np.linspace(8, 128, 20)  # 调整范围
    matrixN_values = np.linspace(8, 128, 20)
    matrixM_grid, matrixN_grid = np.meshgrid(matrixM_values, matrixN_values)
    
    # 计算TC_TFLOPC - 修正计算
    # TC_TFLOPC = matrixM * matrixN * redDim * 2 (因为每个MAC是2个操作)
    TC_TFLOPC_grid = 2 * matrixM_grid * matrixN_grid * redDim
    
    # 计算TC_TOPS (Tera Operations Per Second)
    # TC_TOPS = frequency_ghz * TC_TFLOPC
    TC_TOPS_grid = frequency_ghz * TC_TFLOPC_grid * 1e-12  # 转换为TOPS
    
    # 从约束关系推导VPU_TFLOPC
    # VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
    VPU_TFLOPC_grid = macro_ops * TC_TFLOPC_grid / tensorK
    
    # 计算VPU_GOPS (Giga Operations Per Second)
    VPU_GOPS_grid = frequency_ghz * VPU_TFLOPC_grid * 1e-9  # 转换为GOPS
    
    # 计算ML（矩阵延迟）- 修正计算
    # ML延迟 = 总矩阵操作数 / 每秒矩阵操作数 × 频率
    total_matrix_ops = tensorM * tensorK * tensorN * 2  # 总矩阵操作数
    ML_grid = total_matrix_ops / (TC_TOPS_grid * 1e12) * frequency_ghz * 1e9  # 转换为cycles
    
    # 计算PL（向量延迟）- 修正计算
    # PL延迟 = 总向量操作数 / 每秒向量操作数 × 频率
    total_vector_ops = tensorM * tensorN * macro_ops
    PL_grid = total_vector_ops / (VPU_GOPS_grid * 1e9) * frequency_ghz * 1e9  # 转换为cycles
    
    # 避免除零错误和无效值
    ML_grid = np.nan_to_num(ML_grid, nan=1e6, posinf=1e6, neginf=1e6)
    PL_grid = np.nan_to_num(PL_grid, nan=1e6, posinf=1e6, neginf=1e6)
    
    # 总延迟 = max(ML, PL)
    max_latency_grid = np.maximum(ML_grid, PL_grid)
    
    # 调试信息
    print(f"固定参数:")
    print(f"  tensorM={tensorM}, tensorK={tensorK}, tensorN={tensorN}")
    print(f"  redDim={redDim}, macro_ops={macro_ops}, frequency={frequency_ghz}GHz")
    print(f"\n扫描范围:")
    print(f"  matrixM: {matrixM_values.min():.1f} - {matrixM_values.max():.1f}")
    print(f"  matrixN: {matrixN_values.min():.1f} - {matrixN_values.max():.1f}")
    print(f"  TC_TOPS: {TC_TOPS_grid.min():.6f} - {TC_TOPS_grid.max():.6f} TOPS")
    print(f"  VPU_GOPS: {VPU_GOPS_grid.min():.3f} - {VPU_GOPS_grid.max():.3f} GOPS")
    print(f"\n延迟范围:")
    print(f"  ML: {ML_grid.min():.2f} - {ML_grid.max():.2f} cycles")
    print(f"  PL: {PL_grid.min():.2f} - {PL_grid.max():.2f} cycles")
    print(f"  max(ML, PL): {max_latency_grid.min():.2f} - {max_latency_grid.max():.2f} cycles")
    
    # 创建3D图
    fig = plt.figure(figsize=(18, 14))
    
    # 子图1: ML延迟
    ax1 = fig.add_subplot(221, projection='3d')
    surf1 = ax1.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, ML_grid,
                             cmap=cm.Reds, alpha=0.8, linewidth=0, 
                             antialiased=True)
    ax1.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=10)
    ax1.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=10)
    ax1.set_zlabel('ML延迟 (Cycles)', fontsize=10, labelpad=10)
    ax1.set_title('ML延迟 (矩阵延迟)', fontsize=12, pad=15)
    ax1.view_init(elev=25, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图2: PL延迟
    ax2 = fig.add_subplot(222, projection='3d')
    surf2 = ax2.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, PL_grid,
                             cmap=cm.Blues, alpha=0.8, linewidth=0, 
                             antialiased=True)
    ax2.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=10)
    ax2.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=10)
    ax2.set_zlabel('PL延迟 (Cycles)', fontsize=10, labelpad=10)
    ax2.set_title('PL延迟 (向量延迟)', fontsize=12, pad=15)
    ax2.view_init(elev=25, azim=45)
    fig.colorbar(surf2, ax=ax2, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图3: max(ML, PL)总延迟
    ax3 = fig.add_subplot(223, projection='3d')
    surf3 = ax3.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, max_latency_grid,
                             cmap=cm.viridis, alpha=0.9, linewidth=0, 
                             antialiased=True)
    ax3.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=10)
    ax3.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=10)
    ax3.set_zlabel('总延迟 (Cycles)', fontsize=10, labelpad=10)
    ax3.set_title('总延迟 max(ML, PL)', fontsize=12, pad=15)
    ax3.view_init(elev=25, azim=45)
    fig.colorbar(surf3, ax=ax3, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图4: 三个延迟的对比（线图）
    ax4 = fig.add_subplot(224)
    
    # 选择中间一行来展示更清晰的数据
    mid_idx = len(matrixM_values) // 2
    TC_TOPS_line = TC_TOPS_grid[mid_idx, :]
    ML_line = ML_grid[mid_idx, :]
    PL_line = PL_grid[mid_idx, :]
    max_latency_line = max_latency_grid[mid_idx, :]
    
    # 过滤掉无效值
    valid_mask = (ML_line < 1e5) & (PL_line < 1e5) & (TC_TOPS_line > 0)
    TC_TOPS_line = TC_TOPS_line[valid_mask]
    ML_line = ML_line[valid_mask]
    PL_line = PL_line[valid_mask]
    max_latency_line = max_latency_line[valid_mask]
    
    if len(TC_TOPS_line) > 0:
        ax4.plot(TC_TOPS_line, ML_line, 'r-', label='ML延迟', linewidth=3, marker='o', markersize=4)
        ax4.plot(TC_TOPS_line, PL_line, 'b-', label='PL延迟', linewidth=3, marker='s', markersize=4)
        ax4.plot(TC_TOPS_line, max_latency_line, 'g--', label='max(ML, PL)', linewidth=3, marker='^', markersize=4)
        ax4.set_xlabel('TC_TOPS (TOPS)', fontsize=11)
        ax4.set_ylabel('延迟 (Cycles)', fontsize=11)
        ax4.set_title('延迟对比 (固定matrixN=中间值)', fontsize=12)
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        ax4.set_yscale('log')  # 使用对数坐标更清晰
    else:
        ax4.text(0.5, 0.5, '无有效数据', ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('延迟对比 (无有效数据)', fontsize=12)
    
    plt.suptitle(f'张量核心与向量处理单元延迟分析\n'
                 f'固定参数: tensorM×K×N={tensorM}×{tensorK}×{tensorN}, redDim={redDim}, '
                 f'macro_ops={macro_ops}, frequency={frequency_ghz}GHz',
                 fontsize=14, fontweight='bold', y=0.95)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig('latency_3d_tc_vpu_fixed.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("\n已保存: latency_3d_tc_vpu_fixed.png")
    plt.show()
    
    # 额外生成一个优化的2D等高线图来更清晰显示关系
    plot_contour_optimized(TC_TOPS_grid, VPU_GOPS_grid, max_latency_grid, ML_grid, PL_grid)


def plot_contour_optimized(TC_TOPS_grid, VPU_GOPS_grid, max_latency_grid, ML_grid, PL_grid):
    """生成优化的等高线图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 等高线图1: 总延迟
    contour1 = ax1.contourf(TC_TOPS_grid, VPU_GOPS_grid, np.log10(max_latency_grid + 1), 
                           levels=20, cmap='viridis', alpha=0.8)
    ax1.set_xlabel('TC_TOPS (TOPS)', fontsize=11)
    ax1.set_ylabel('VPU_GOPS (GOPS)', fontsize=11)
    ax1.set_title('总延迟等高线图 (log10 scale)', fontsize=12)
    plt.colorbar(contour1, ax=ax1, label='log10(延迟)')
    
    # 等高线图2: ML vs PL 延迟平衡点
    latency_ratio = ML_grid / (PL_grid + 1e-9)  # 避免除零
    contour2 = ax2.contourf(TC_TOPS_grid, VPU_GOPS_grid, latency_ratio, 
                           levels=20, cmap='coolwarm', alpha=0.8)
    ax2.contour(TC_TOPS_grid, VPU_GOPS_grid, latency_ratio, 
               levels=[0.5, 1.0, 2.0], colors='black', linestyles='--', linewidths=1)
    ax2.set_xlabel('TC_TOPS (TOPS)', fontsize=11)
    ax2.set_ylabel('VPU_GOPS (GOPS)', fontsize=11)
    ax2.set_title('ML/PL延迟比例 (ML延迟 ÷ PL延迟)', fontsize=12)
    plt.colorbar(contour2, ax=ax2, label='ML延迟/PL延迟')
    
    # 标记平衡点 (ML = PL)
    balance_mask = np.abs(latency_ratio - 1) < 0.1
    if np.any(balance_mask):
        balance_points_TC = TC_TOPS_grid[balance_mask]
        balance_points_VPU = VPU_GOPS_grid[balance_mask]
        ax2.scatter(balance_points_TC, balance_points_VPU, c='yellow', s=20, 
                   edgecolors='black', label='ML=PL平衡点')
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig('latency_contour_optimized.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("已保存: latency_contour_optimized.png")
    plt.show()


if __name__ == "__main__":
    print("=" * 60)
    print("生成总延迟3D图 (修复版)")
    print("=" * 60)
    print()
    plot_latency_3d_tc_vpu()
    print()
    print("完成！")