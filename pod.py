import numpy as np
from scipy.linalg import svd
from scipy.sparse import diags
import matplotlib.pyplot as plt

def solve_heat_equation(L=1.0, N=100, t_steps=200, dt=0.001, kappa=1.0, 
                       heat_source_range=(40, 60), heat_source_temp=100.0):
    """
    求解一维热传导方程并收集快照
    
    参数:
        L: float, 杆长
        N: int, 节点数
        t_steps: int, 时间步数
        dt: float, 时间步长
        kappa: float, 热扩散率
        heat_source_range: tuple, 热源范围
        heat_source_temp: float, 热源温度
    
    返回:
        X: ndarray, 快照矩阵
        x: ndarray, 空间网格点
        t: ndarray, 时间点
    """
    print("\n=== 开始求解热传导方程 ===")
    print(f"问题参数:")
    print(f"- 杆长: {L}m")
    print(f"- 节点数: {N}")
    print(f"- 时间步数: {t_steps}")
    print(f"- 时间步长: {dt}s")
    print(f"- 热扩散率: {kappa}")
    print(f"- 热源范围: {heat_source_range}")
    print(f"- 热源温度: {heat_source_temp}°C")
    
    # 空间和时间网格
    x = np.linspace(0, L, N)
    dx = L / (N - 1)
    t = np.arange(0, t_steps * dt, dt)
    print(f"\n网格信息:")
    print(f"- 空间步长: {dx:.4f}m")
    print(f"- 总计算时间: {t[-1]:.2f}s")
    
    # 检查CFL条件
    cfl = kappa * dt / (dx**2)
    print(f"\nCFL数: {cfl:.4f}")
    if cfl > 0.5:
        print("警告: CFL数大于0.5，可能导致数值不稳定")
    
    # 全阶刚度矩阵 (热传导)
    A = diags([-kappa*np.ones(N-1), 2*kappa*np.ones(N), -kappa*np.ones(N-1)], 
              [-1, 0, 1]).toarray() / (dx**2)
    print("\n已构建刚度矩阵")
    
    # 生成快照矩阵
    X = np.zeros((N, t_steps))
    T = np.zeros(N)
    T[heat_source_range[0]:heat_source_range[1]] = heat_source_temp
    print("\n初始条件设置完成")
    
    # 时间迭代
    print("\n开始时间迭代...")
    for i in range(t_steps):
        T_new = T - dt * A @ T
        
        # 检查数值稳定性
        if np.any(np.isnan(T_new)) or np.any(np.isinf(T_new)):
            print(f"\n警告: 在第 {i+1} 步出现数值不稳定")
            print(f"最大温度值: {np.max(np.abs(T)):.2e}")
            break
            
        T = T_new
        X[:, i] = T
        
        if (i + 1) % 50 == 0:
            print(f"完成 {i + 1}/{t_steps} 步 ({(i + 1)/t_steps*100:.1f}%)")
            print(f"当前最大温度: {np.max(np.abs(T)):.2e}")
    
    print("\n时间迭代完成")
    return X, x, t

def perform_pod(X, n_modes=10):
    """
    执行POD分解
    
    参数:
        X: ndarray, 快照矩阵
        n_modes: int, 保留的模态数
    
    返回:
        U: ndarray, 左奇异向量
        S: ndarray, 奇异值
        V: ndarray, 右奇异向量
        energy: float, 能量占比
    """
    print("\n=== 开始POD分解 ===")
    print(f"快照矩阵维度: {X.shape}")
    print(f"保留模态数: {n_modes}")
    
    # 检查快照矩阵的有效性
    if np.any(np.isnan(X)) or np.any(np.isinf(X)):
        print("错误: 快照矩阵包含无效值")
        return None, None, None, None
    
    U, S, V = svd(X, full_matrices=False)
    energy = np.sum(S[:n_modes]**2) / np.sum(S**2)
    
    print("\nPOD分解结果:")
    print(f"- 奇异值数量: {len(S)}")
    print(f"- 前{n_modes}个模态的能量占比: {energy:.2%}")
    print("\n前5个奇异值:")
    for i in range(min(5, len(S))):
        print(f"σ{i+1} = {S[i]:.4e}")
    
    return U[:, :n_modes], S[:n_modes], V[:n_modes, :], energy

def reconstruct_solution(U, S, V, n_modes):
    """
    使用POD模态重构解
    
    参数:
        U: ndarray, POD模态
        S: ndarray, 奇异值
        V: ndarray, 时间系数
        n_modes: int, 使用的模态数
    
    返回:
        X_reconstructed: ndarray, 重构的解
    """
    print("\n=== 开始重构解 ===")
    print(f"使用 {n_modes} 个模态进行重构")
    
    if U is None or S is None or V is None:
        print("错误: POD分解结果无效")
        return None
    
    X_reconstructed = U[:, :n_modes] @ np.diag(S[:n_modes]) @ V[:n_modes, :]
    print("重构完成")
    
    return X_reconstructed

def plot_results(x, t, X_full, X_rom, n_modes, energy):
    """
    可视化结果
    
    参数:
        x: ndarray, 空间网格点
        t: ndarray, 时间点
        X_full: ndarray, 全阶解
        X_rom: ndarray, 降阶解
        n_modes: int, 使用的模态数
        energy: float, 能量占比
    """
    if X_full is None or X_rom is None:
        print("错误: 无法绘制结果，解无效")
        return
        
    print("\n=== 开始绘制结果 ===")
    
    plt.figure(figsize=(15, 5))
    
    # 绘制初始温度分布
    plt.subplot(131)
    plt.plot(x, X_full[:, 0], 'b-', label='Full-order')
    plt.plot(x, X_rom[:, 0], 'r--', label='ROM')
    plt.title('Initial Temperature')
    plt.xlabel('Position')
    plt.ylabel('Temperature')
    plt.legend()
    
    # 绘制最终温度分布
    plt.subplot(132)
    plt.plot(x, X_full[:, -1], 'b-', label='Full-order')
    plt.plot(x, X_rom[:, -1], 'r--', label='ROM')
    plt.title('Final Temperature')
    plt.xlabel('Position')
    plt.ylabel('Temperature')
    plt.legend()
    
    # 绘制误差
    plt.subplot(133)
    error = np.linalg.norm(X_full - X_rom, axis=0) / np.linalg.norm(X_full, axis=0)
    plt.semilogy(t, error)
    plt.title(f'Relative Error (Energy: {energy:.2%})')
    plt.xlabel('Time')
    plt.ylabel('Relative Error')
    
    plt.tight_layout()
    print("图形绘制完成")
    plt.show()

def main():
    print("=== 开始热传导POD降阶模拟 ===")
    
    # 求解全阶模型
    X_full, x, t = solve_heat_equation()
    
    # 检查全阶解的有效性
    if X_full is None or np.any(np.isnan(X_full)) or np.any(np.isinf(X_full)):
        print("错误: 全阶解无效")
        return
    
    # 执行POD分解
    U, S, V, energy = perform_pod(X_full, n_modes=10)
    
    # 检查POD分解结果
    if U is None or S is None or V is None:
        print("错误: POD分解失败")
        return
    
    # 重构解
    X_rom = reconstruct_solution(U, S, V, n_modes=10)
    
    # 检查重构解的有效性
    if X_rom is None:
        print("错误: 重构解无效")
        return
    
    # 计算误差
    error = np.linalg.norm(X_full - X_rom) / np.linalg.norm(X_full)
    print("\n=== 最终结果 ===")
    print(f"相对误差: {error:.2%}")
    print(f"能量捕获率: {energy:.2%}")
    
    # 可视化结果
    plot_results(x, t, X_full, X_rom, n_modes=10, energy=energy)

if __name__ == "__main__":
    main()