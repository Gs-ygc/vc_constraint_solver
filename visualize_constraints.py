#!/usr/bin/env python3
"""
约束关系可视化
展示TC_TOPS、tensorK与VPU_GOPS的关系，以及时延与算力的关系图
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from constraint_solver import ConstraintSolver

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_vpu_gops_vs_tc_tops_tensork():
    """
    图1: 展示TC_TOPS和tensorK如何共同决定VPU_GOPS
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorN = 128
    
    # 扫描范围
    TC_TOPS_range = np.linspace(0.1, 10.0, 100)  # TOPS
    tensorK_values = [64, 128, 256, 512, 1024]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = cm.viridis(np.linspace(0, 1, len(tensorK_values)))
    
    for i, tensorK in enumerate(tensorK_values):
        # 从TC_TOPS计算TC_TFLOPC
        # TC_TOPS = frequency_ghz * 2 * TC_TFLOPC * 1e-3
        # TC_TFLOPC = TC_TOPS * 1000 / (2 * frequency_ghz)
        TC_TFLOPC_values = TC_TOPS_range * 1000 / (2 * frequency_ghz)
        
        # 计算VPU_TFLOPC
        # VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
        VPU_TFLOPC_values = macro_ops * TC_TFLOPC_values / tensorK
        
        # 计算VPU_GOPS
        # VPU_GOPS = frequency_ghz * VPU_TFLOPC / 1e9
        VPU_GOPS_values = frequency_ghz * VPU_TFLOPC_values / 1e9
        
        ax.plot(TC_TOPS_range, VPU_GOPS_values, 
                label=f'tensorK={tensorK}', 
                color=colors[i], linewidth=2)
    
    ax.set_xlabel('TC_TOPS (Matrix算力, TOPS)', fontsize=12)
    ax.set_ylabel('VPU_GOPS (向量算力, GOPS)', fontsize=12)
    ax.set_title(f'VPU_GOPS vs TC_TOPS (不同tensorK值)\n'
                 f'固定参数: tensorM={tensorM}, tensorN={tensorN}, '
                 f'macro_ops={macro_ops}, frequency={frequency_ghz}GHz', 
                 fontsize=13)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 添加公式说明
    textstr = f'公式: VPU_GOPS = macro_ops × TC_TOPS × 500 / tensorK\n'
    textstr += f'      (在{frequency_ghz}GHz下)'
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, 
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('vpu_gops_vs_tc_tops_tensork.png', dpi=300, bbox_inches='tight')
    print("已保存: vpu_gops_vs_tc_tops_tensork.png")
    plt.close()


def plot_latency_vs_tc_tops_with_core_switch():
    """
    图2: 展示时延与TC_TOPS的关系，包含核心切换的拐点
    假设：当TC_TOPS超过某个阈值时，使用小核心；否则使用大核心
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorN = 128
    
    # 不同tensorK值（代表不同的向量能力）
    tensorK_configs = [
        {'tensorK': 64, 'label': 'tensorK=64 (高向量能力)', 'color': 'blue'},
        {'tensorK': 128, 'label': 'tensorK=128 (中向量能力)', 'color': 'green'},
        {'tensorK': 256, 'label': 'tensorK=256 (低向量能力)', 'color': 'red'},
    ]
    
    # 核心切换阈值（假设值，可以根据实际需求调整）
    core_switch_threshold = 2.0  # TOPS
    
    fig, axes = plt.subplots(1, len(tensorK_configs), figsize=(18, 5))
    
    for idx, config in enumerate(tensorK_configs):
        tensorK = config['tensorK']
        ax = axes[idx]
        
        # 扫描TC_TOPS范围
        TC_TOPS_range = np.linspace(0.1, 10.0, 200)
        
        # 计算TC_TFLOPC
        TC_TFLOPC_values = TC_TOPS_range * 1000 / (2 * frequency_ghz)
        
        # 计算ML（矩阵延迟）
        ML_values = (tensorM * tensorK * tensorN) / TC_TFLOPC_values
        
        # 计算VPU_TFLOPC和PL（向量延迟）
        VPU_TFLOPC_values = macro_ops * TC_TFLOPC_values / tensorK
        PL_values = (tensorM * tensorN / VPU_TFLOPC_values) * macro_ops
        
        # 分段函数：根据TC_TOPS选择使用大核心还是小核心
        # 假设：TC_TOPS < threshold 使用大核心（延迟较高但功耗低）
        #       TC_TOPS >= threshold 使用小核心（延迟较低但功耗高）
        # 这里用ML作为大核心延迟，PL作为小核心延迟
        # 实际应用中，可能需要根据具体硬件特性调整
        
        # 方案1：简单的分段函数
        # 大核心：延迟 = ML * 1.2（假设大核心慢20%）
        # 小核心：延迟 = PL
        latency_large_core = ML_values * 1.2
        latency_small_core = PL_values
        
        # 分段延迟：在阈值处切换
        latency_combined = np.where(
            TC_TOPS_range < core_switch_threshold,
            latency_large_core,
            latency_small_core
        )
        
        # 绘制不同延迟曲线
        ax.plot(TC_TOPS_range, ML_values, '--', 
                label='ML (矩阵延迟)', color='gray', alpha=0.7, linewidth=1.5)
        ax.plot(TC_TOPS_range, PL_values, '--', 
                label='PL (向量延迟)', color='orange', alpha=0.7, linewidth=1.5)
        ax.plot(TC_TOPS_range, latency_combined, '-', 
                label='实际延迟（分段）', color=config['color'], linewidth=2.5)
        
        # 标记拐点
        threshold_idx = np.argmin(np.abs(TC_TOPS_range - core_switch_threshold))
        ax.axvline(x=core_switch_threshold, color='red', linestyle=':', 
                  linewidth=2, alpha=0.7, label=f'切换阈值={core_switch_threshold}TOPS')
        ax.plot(core_switch_threshold, latency_combined[threshold_idx], 
               'ro', markersize=10, label='拐点')
        
        ax.set_xlabel('TC_TOPS (Matrix算力, TOPS)', fontsize=11)
        ax.set_ylabel('时延 (Cycles)', fontsize=11)
        ax.set_title(f'{config["label"]}\n'
                     f'tensorM={tensorM}, tensorN={tensorN}, macro_ops={macro_ops}',
                     fontsize=12)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('时延 vs TC_TOPS (包含核心切换拐点)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('latency_vs_tc_tops_with_core_switch.png', dpi=300, bbox_inches='tight')
    print("已保存: latency_vs_tc_tops_with_core_switch.png")
    plt.close()


def plot_3d_vpu_gops():
    """
    图3: 3D图展示TC_TOPS、tensorK与VPU_GOPS的三维关系
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    
    # 创建网格
    TC_TOPS_range = np.linspace(0.5, 10.0, 50)
    tensorK_range = np.linspace(64, 1024, 50)
    TC_TOPS_grid, tensorK_grid = np.meshgrid(TC_TOPS_range, tensorK_range)
    
    # 计算VPU_GOPS
    # VPU_GOPS = macro_ops * TC_TOPS * 500 / tensorK (在2GHz下)
    VPU_GOPS_grid = macro_ops * TC_TOPS_grid * 500 / tensorK_grid
    
    # 创建3D图
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(TC_TOPS_grid, tensorK_grid, VPU_GOPS_grid,
                          cmap=cm.viridis, alpha=0.8, linewidth=0, antialiased=True)
    
    ax.set_xlabel('TC_TOPS (Matrix算力, TOPS)', fontsize=11)
    ax.set_ylabel('tensorK', fontsize=11)
    ax.set_zlabel('VPU_GOPS (向量算力, GOPS)', fontsize=11)
    ax.set_title(f'VPU_GOPS vs TC_TOPS & tensorK\n'
                 f'固定参数: macro_ops={macro_ops}, frequency={frequency_ghz}GHz',
                 fontsize=13)
    
    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20, label='VPU_GOPS (GOPS)')
    
    plt.tight_layout()
    plt.savefig('vpu_gops_3d.png', dpi=300, bbox_inches='tight')
    print("已保存: vpu_gops_3d.png")
    plt.close()


def plot_latency_contour():
    """
    图4: 等高线图展示不同TC_TOPS和tensorK组合下的时延
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorN = 128
    
    # 创建网格
    TC_TOPS_range = np.linspace(0.5, 10.0, 100)
    tensorK_range = np.linspace(64, 1024, 100)
    TC_TOPS_grid, tensorK_grid = np.meshgrid(TC_TOPS_range, tensorK_range)
    
    # 计算TC_TFLOPC
    TC_TFLOPC_grid = TC_TOPS_grid * 1000 / (2 * frequency_ghz)
    
    # 计算ML（矩阵延迟）
    ML_grid = (tensorM * tensorK_grid * tensorN) / TC_TFLOPC_grid
    
    # 计算PL（向量延迟）
    VPU_TFLOPC_grid = macro_ops * TC_TFLOPC_grid / tensorK_grid
    PL_grid = (tensorM * tensorN / VPU_TFLOPC_grid) * macro_ops
    
    # 使用ML和PL中的较大值（瓶颈延迟）
    latency_grid = np.maximum(ML_grid, PL_grid)
    
    # 创建等高线图
    fig, ax = plt.subplots(figsize=(10, 8))
    
    contour = ax.contourf(TC_TOPS_grid, tensorK_grid, latency_grid, 
                          levels=20, cmap=cm.viridis, alpha=0.8)
    contour_lines = ax.contour(TC_TOPS_grid, tensorK_grid, latency_grid,
                               levels=20, colors='black', alpha=0.3, linewidths=0.5)
    ax.clabel(contour_lines, inline=True, fontsize=8, fmt='%.0f')
    
    ax.set_xlabel('TC_TOPS (Matrix算力, TOPS)', fontsize=12)
    ax.set_ylabel('tensorK', fontsize=12)
    ax.set_title(f'时延等高线图 (ML和PL的最大值)\n'
                 f'固定参数: tensorM={tensorM}, tensorN={tensorN}, '
                 f'macro_ops={macro_ops}, frequency={frequency_ghz}GHz',
                 fontsize=13)
    
    # 添加颜色条
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('时延 (Cycles)', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('latency_contour.png', dpi=300, bbox_inches='tight')
    print("已保存: latency_contour.png")
    plt.close()


def plot_latency_3d_tc_vpu():
    """
    图5: 3D图展示TC_TOPS、VPU_GOPS与延迟的关系
    固定tensorK等参数，只变化matrixM和matrixN来改变TC_TOPS
    X轴: TC_TOPS (Matrix算力)
    Y轴: VPU_GOPS (向量算力)
    Z轴: ML延迟、PL延迟、max(ML, PL)总延迟
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorK = 128  # 固定tensorK
    tensorN = 128
    redDim = 32  # 固定redDim
    
    # 扫描matrixM和matrixN来改变TC_TOPS
    matrixM_values = np.linspace(4, 64, 30)
    matrixN_values = np.linspace(4, 64, 30)
    matrixM_grid, matrixN_grid = np.meshgrid(matrixM_values, matrixN_values)
    
    # 计算TC_TFLOPC
    # TC_TFLOPC = matrixM * matrixN * redDim
    TC_TFLOPC_grid = matrixM_grid * matrixN_grid * redDim
    
    # 计算TC_TOPS
    # TC_TOPS = frequency_ghz * 2 * TC_TFLOPC * 1e-3
    TC_TOPS_grid = frequency_ghz * 2 * TC_TFLOPC_grid * 1e-3
    
    # 从约束关系推导VPU_TFLOPC
    # VPU_TFLOPC = macro_ops * TC_TFLOPC / tensorK
    VPU_TFLOPC_grid = macro_ops * TC_TFLOPC_grid / tensorK
    
    # 计算VPU_GOPS
    # VPU_GOPS = frequency_ghz * VPU_TFLOPC
    VPU_GOPS_grid = frequency_ghz * VPU_TFLOPC_grid
    
    # 计算ML（矩阵延迟）
    # ML = tensorM * tensorK * tensorN / TC_TFLOPC
    ML_grid = (tensorM * tensorK * tensorN) / TC_TFLOPC_grid
    
    # 计算PL（向量延迟）
    # PL = (tensorM * tensorN / VPU_TFLOPC) * macro_ops
    PL_grid = (tensorM * tensorN / VPU_TFLOPC_grid) * macro_ops
    
    # 总延迟 = max(ML, PL)
    max_latency_grid = np.maximum(ML_grid, PL_grid)
    
    # 创建3D图
    fig = plt.figure(figsize=(16, 12))
    
    # 子图1: ML延迟
    ax1 = fig.add_subplot(221, projection='3d')
    surf1 = ax1.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, ML_grid,
                             cmap=cm.Reds, alpha=0.8, linewidth=0, 
                             antialiased=True, edgecolor='none')
    ax1.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=8)
    ax1.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=8)
    ax1.set_zlabel('ML延迟 (Cycles)', fontsize=10, labelpad=8)
    ax1.set_title('ML延迟 (矩阵延迟)', fontsize=11, pad=10)
    ax1.view_init(elev=30, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图2: PL延迟
    ax2 = fig.add_subplot(222, projection='3d')
    surf2 = ax2.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, PL_grid,
                             cmap=cm.Blues, alpha=0.8, linewidth=0, 
                             antialiased=True, edgecolor='none')
    ax2.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=8)
    ax2.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=8)
    ax2.set_zlabel('PL延迟 (Cycles)', fontsize=10, labelpad=8)
    ax2.set_title('PL延迟 (向量延迟)', fontsize=11, pad=10)
    ax2.view_init(elev=30, azim=45)
    fig.colorbar(surf2, ax=ax2, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图3: max(ML, PL)总延迟
    ax3 = fig.add_subplot(223, projection='3d')
    surf3 = ax3.plot_surface(TC_TOPS_grid, VPU_GOPS_grid, max_latency_grid,
                             cmap=cm.viridis, alpha=0.9, linewidth=0, 
                             antialiased=True, edgecolor='none')
    ax3.set_xlabel('TC_TOPS (TOPS)', fontsize=10, labelpad=8)
    ax3.set_ylabel('VPU_GOPS (GOPS)', fontsize=10, labelpad=8)
    ax3.set_zlabel('总延迟 (Cycles)', fontsize=10, labelpad=8)
    ax3.set_title('总延迟 max(ML, PL)', fontsize=11, pad=10)
    ax3.view_init(elev=30, azim=45)
    fig.colorbar(surf3, ax=ax3, shrink=0.6, aspect=20, pad=0.1)
    
    # 子图4: 三个延迟的对比（线图）
    ax4 = fig.add_subplot(224)
    # 选择一条对角线路径来展示
    diag_idx = np.arange(min(len(matrixM_values), len(matrixN_values)))
    TC_TOPS_diag = TC_TOPS_grid[diag_idx, diag_idx]
    ML_diag = ML_grid[diag_idx, diag_idx]
    PL_diag = PL_grid[diag_idx, diag_idx]
    max_latency_diag = max_latency_grid[diag_idx, diag_idx]
    
    ax4.plot(TC_TOPS_diag, ML_diag, 'r-', label='ML延迟', linewidth=2)
    ax4.plot(TC_TOPS_diag, PL_diag, 'b-', label='PL延迟', linewidth=2)
    ax4.plot(TC_TOPS_diag, max_latency_diag, 'g-', label='max(ML, PL)', linewidth=2, linestyle='--')
    ax4.set_xlabel('TC_TOPS (TOPS)', fontsize=11)
    ax4.set_ylabel('延迟 (Cycles)', fontsize=11)
    ax4.set_title('延迟对比 (对角线路径)', fontsize=11)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'延迟分析：固定tensorK={tensorK}, 变化matrixM和matrixN\n'
                 f'固定参数: tensorM={tensorM}, tensorN={tensorN}, redDim={redDim}, '
                 f'macro_ops={macro_ops}, frequency={frequency_ghz}GHz',
                 fontsize=13, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('latency_3d_tc_vpu.png', dpi=300, bbox_inches='tight')
    print("已保存: latency_3d_tc_vpu.png")
    plt.close()


def plot_core_selection_map():
    """
    图6: 核心选择映射图 - 展示在什么条件下选择大核心还是小核心
    """
    solver = ConstraintSolver()
    
    # 固定参数
    frequency_ghz = 2.0
    macro_ops = 8.0
    tensorM = 128
    tensorN = 128
    
    # 创建网格
    TC_TOPS_range = np.linspace(0.5, 10.0, 100)
    tensorK_range = np.linspace(64, 1024, 100)
    TC_TOPS_grid, tensorK_grid = np.meshgrid(TC_TOPS_range, tensorK_range)
    
    # 计算TC_TFLOPC
    TC_TFLOPC_grid = TC_TOPS_grid * 1000 / (2 * frequency_ghz)
    
    # 计算ML和PL
    ML_grid = (tensorM * tensorK_grid * tensorN) / TC_TFLOPC_grid
    VPU_TFLOPC_grid = macro_ops * TC_TFLOPC_grid / tensorK_grid
    PL_grid = (tensorM * tensorN / VPU_TFLOPC_grid) * macro_ops
    
    # 核心选择策略：
    # 如果ML > PL，选择大核心（矩阵计算是瓶颈）
    # 如果PL > ML，选择小核心（向量计算是瓶颈）
    # 如果ML ≈ PL，选择平衡配置
    core_selection = np.zeros_like(ML_grid)
    core_selection[ML_grid > PL_grid * 1.1] = 1  # 大核心
    core_selection[PL_grid > ML_grid * 1.1] = 2  # 小核心
    # 其他情况为平衡（0）
    
    # 创建映射图
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 使用自定义颜色映射
    from matplotlib.colors import ListedColormap
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    cmap_custom = ListedColormap(colors)
    
    im = ax.contourf(TC_TOPS_grid, tensorK_grid, core_selection,
                    levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap_custom, alpha=0.7)
    
    # 添加边界线
    ax.contour(TC_TOPS_grid, tensorK_grid, core_selection,
              levels=[0.5, 1.5], colors='black', linewidths=2)
    
    ax.set_xlabel('TC_TOPS (Matrix算力, TOPS)', fontsize=12)
    ax.set_ylabel('tensorK', fontsize=12)
    ax.set_title(f'核心选择映射图\n'
                 f'固定参数: tensorM={tensorM}, tensorN={tensorN}, '
                 f'macro_ops={macro_ops}, frequency={frequency_ghz}GHz',
                 fontsize=13)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', label='平衡配置 (ML ≈ PL)'),
        Patch(facecolor='lightgreen', label='大核心 (ML > PL, 矩阵瓶颈)'),
        Patch(facecolor='lightcoral', label='小核心 (PL > ML, 向量瓶颈)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('core_selection_map.png', dpi=300, bbox_inches='tight')
    print("已保存: core_selection_map.png")
    plt.close()


def main():
    """主函数：生成所有可视化图表"""
    print("=" * 60)
    print("约束关系可视化")
    print("=" * 60)
    print()
    
    print("正在生成图表...")
    print()
    
    # 图1: VPU_GOPS vs TC_TOPS (不同tensorK)
    print("1. 生成 VPU_GOPS vs TC_TOPS 关系图...")
    plot_vpu_gops_vs_tc_tops_tensork()
    print()
    
    # 图2: 时延 vs TC_TOPS (包含核心切换拐点)
    print("2. 生成 时延 vs TC_TOPS (核心切换) 关系图...")
    plot_latency_vs_tc_tops_with_core_switch()
    print()
    
    # 图3: 3D图
    print("3. 生成 VPU_GOPS 3D关系图...")
    plot_3d_vpu_gops()
    print()
    
    # 图4: 等高线图
    print("4. 生成 时延等高线图...")
    plot_latency_contour()
    print()
    
    # 图5: 核心选择映射图
    print("5. 生成 核心选择映射图...")
    plot_core_selection_map()
    print()
    
    # 图6: 3D图 - TC_TOPS vs VPU_GOPS vs 总延迟
    print("6. 生成 总延迟3D图 (TC_TOPS vs VPU_GOPS)...")
    plot_latency_3d_tc_vpu()
    print()
    
    print("=" * 60)
    print("所有图表生成完成！")
    print("=" * 60)
    print()
    print("生成的图表文件：")
    print("  1. vpu_gops_vs_tc_tops_tensork.png")
    print("  2. latency_vs_tc_tops_with_core_switch.png")
    print("  3. vpu_gops_3d.png")
    print("  4. latency_contour.png")
    print("  5. core_selection_map.png")
    print("  6. latency_3d_tc_vpu.png")


if __name__ == "__main__":
    main()

