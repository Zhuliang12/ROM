import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, eig
from scipy.interpolate import griddata
import time
import os
import sys

# --------- 字体设置（自动降级） ---------
def set_chinese_font():
    font_candidates = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    for font in font_candidates:
        plt.rcParams['font.sans-serif'] = [font]
        try:
            plt.figure()
            plt.title('测试中文')
            plt.close()
            print(f"[INFO] 使用字体: {font}")
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False
set_chinese_font()

# --------- 路径设置 ---------
RESULT_DIR = os.path.join(os.path.dirname(__file__), 'result')
ANIMATION_DIR = os.path.join(os.path.dirname(__file__), 'result')
IMG_PATH = os.path.join(RESULT_DIR, 'dmd_demo_results.png')
GIF_PATH = os.path.join(ANIMATION_DIR, 'dmd_comparison.gif')

# --------- 预测函数 ---------
def predict_future_states(Phi, eigenvalues, b, nt_train, predict_steps=50, dt=0.1):
    """
    DMD预测函数：预测未来时刻的系统状态
    
    参数:
    - Phi: DMD模态矩阵
    - eigenvalues: DMD特征值
    - b: 初始幅值
    - nt_train: 训练时间步数
    - predict_steps: 预测步数
    - dt: 时间步长
    
    返回:
    - predicted_states: 预测状态矩阵 (空间维度, 预测步数)
    - time_dynamics: 时间动力学 (模态数, 预测步数)
    - t_predict: 预测时间序列
    """
    print(f"\n开始DMD预测，预测步数: {predict_steps}")
    start_time = time.time()
    
    # 预测时间序列
    t_predict = np.arange(nt_train, nt_train + predict_steps)
    
    # 计算预测时间动力学
    time_dynamics = np.zeros((len(eigenvalues), predict_steps), dtype=np.complex128)
    for i, t in enumerate(range(nt_train, nt_train + predict_steps)):
        time_dynamics[:, i] = b * np.power(eigenvalues, t)
    
    # 计算预测状态
    predicted_states = Phi @ time_dynamics
    
    print(f"DMD预测完成! 耗时: {time.time()-start_time:.2f}s")
    print(f"预测状态矩阵尺寸: {predicted_states.shape}")
    
    return predicted_states, time_dynamics, t_predict

def save_prediction_results(predicted_states, time_dynamics, t_predict, save_dir, prefix="dmd_prediction"):
    """
    保存预测结果
    
    参数:
    - predicted_states: 预测状态矩阵
    - time_dynamics: 时间动力学
    - t_predict: 预测时间序列
    - save_dir: 保存目录
    - prefix: 文件前缀
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存为.npy格式（便于后续分析）
        np.save(os.path.join(save_dir, f"{prefix}_states.npy"), predicted_states)
        np.save(os.path.join(save_dir, f"{prefix}_dynamics.npy"), time_dynamics)
        np.save(os.path.join(save_dir, f"{prefix}_time.npy"), t_predict)
        
        # 保存为.csv格式（便于其他软件读取）
        # 将预测状态展平为2D矩阵 (时间步数, 空间点数)
        states_2d = predicted_states.T  # 转置为 (时间步数, 空间点数)
        np.savetxt(os.path.join(save_dir, f"{prefix}_states.csv"), states_2d, delimiter=',')
        np.savetxt(os.path.join(save_dir, f"{prefix}_time.csv"), t_predict, delimiter=',')
        
        print(f"预测结果已保存到: {save_dir}")
        print(f"  - {prefix}_states.npy: 预测状态矩阵")
        print(f"  - {prefix}_dynamics.npy: 时间动力学")
        print(f"  - {prefix}_time.npy: 预测时间序列")
        print(f"  - {prefix}_states.csv: 预测状态矩阵(CSV)")
        print(f"  - {prefix}_time.csv: 预测时间序列(CSV)")
        
    except Exception as e:
        print(f"[ERROR] 预测结果保存失败: {e}")

def save_dmd_model(Phi, eigenvalues, b, r, dt, save_dir, model_name="dmd_model"):
    """
    保存DMD模型参数
    
    参数:
    - Phi: DMD模态矩阵
    - eigenvalues: DMD特征值
    - b: 初始幅值
    - r: 模态数
    - dt: 时间步长
    - save_dir: 保存目录
    - model_name: 模型文件名
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存为.npz格式（便于后续加载）
        model_path = os.path.join(save_dir, f"{model_name}.npz")
        np.savez(model_path,
                 Phi=Phi,
                 eigenvalues=eigenvalues,
                 b=b,
                 r=r,
                 dt=dt)
        
        # 保存为.txt格式（便于查看）
        txt_path = os.path.join(save_dir, f"{model_name}_info.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"DMD模型参数信息\n")
            f.write(f"================\n")
            f.write(f"模态数: {r}\n")
            f.write(f"时间步长: {dt}\n")
            f.write(f"Phi矩阵尺寸: {Phi.shape}\n")
            f.write(f"特征值数量: {len(eigenvalues)}\n")
            f.write(f"初始幅值数量: {len(b)}\n")
            f.write(f"\n特征值:\n")
            for i, val in enumerate(eigenvalues):
                f.write(f"  λ{i+1} = {val:.6f}\n")
            f.write(f"\n初始幅值:\n")
            for i, val in enumerate(b):
                f.write(f"  b{i+1} = {val:.6f}\n")
        
        print(f"DMD模型已保存到: {save_dir}")
        print(f"  - {model_name}.npz: 模型参数文件")
        print(f"  - {model_name}_info.txt: 模型信息文件")
        
    except Exception as e:
        print(f"[ERROR] DMD模型保存失败: {e}")

def load_dmd_model(model_path):
    """
    加载DMD模型参数
    
    参数:
    - model_path: 模型文件路径
    
    返回:
    - Phi: DMD模态矩阵
    - eigenvalues: DMD特征值
    - b: 初始幅值
    - r: 模态数
    - dt: 时间步长
    """
    try:
        data = np.load(model_path)
        Phi = data['Phi']
        eigenvalues = data['eigenvalues']
        b = data['b']
        r = data['r']
        dt = data['dt']
        
        print(f"DMD模型已从 {model_path} 加载")
        print(f"  模态数: {r}")
        print(f"  时间步长: {dt}")
        print(f"  Phi矩阵尺寸: {Phi.shape}")
        
        return Phi, eigenvalues, b, r, dt
        
    except Exception as e:
        print(f"[ERROR] DMD模型加载失败: {e}")
        return None, None, None, None, None

def predict_single_time(Phi, eigenvalues, b, target_time, dt, nx=80, ny=60):
    """
    模式一：预测单个时间点的状态
    
    参数:
    - target_time: 目标时间点
    - dt: 时间步长
    - nx, ny: 网格尺寸
    
    返回:
    - predicted_state: 预测状态
    """
    print(f"预测时间点: t = {target_time:.1f}s")
    
    # 计算时间动力学
    time_dynamics = b * np.power(eigenvalues, target_time / dt)
    
    # 计算预测状态
    predicted_state = Phi @ time_dynamics
    
    return predicted_state

def predict_time_series(Phi, eigenvalues, b, start_time, end_time, num_steps, dt, nx=80, ny=60):
    """
    模式二：预测时间序列
    
    参数:
    - start_time: 开始时间
    - end_time: 结束时间
    - num_steps: 时间步数
    - dt: 时间步长
    - nx, ny: 网格尺寸
    
    返回:
    - predicted_states: 预测状态序列
    - time_series: 时间序列
    """
    print(f"预测时间序列: t = {start_time:.1f}s 到 {end_time:.1f}s")
    
    time_series = np.linspace(start_time, end_time, num_steps)
    predicted_states = np.zeros((Phi.shape[0], num_steps), dtype=np.complex128)
    
    for i, t in enumerate(time_series):
        time_dynamics = b * np.power(eigenvalues, t / dt)
        predicted_states[:, i] = Phi @ time_dynamics
    
    return predicted_states, time_series

def visualize_single_prediction(predicted_state, nx=80, ny=60, target_time=0.0, save_path=None):
    """
    可视化单个时间点的预测结果
    """
    # 创建网格
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    # 计算涡量
    vort = compute_vorticity(predicted_state[:nx*ny], predicted_state[nx*ny:], nx, ny)
    vort_grid = vort.reshape(ny, nx)
    
    # 可视化
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    c = ax.contourf(X_grid, Y_grid, vort_grid, levels=50, cmap='viridis')
    ax.set_title(f'DMD预测涡量场 t={target_time:.1f}s')
    fig.colorbar(c, ax=ax, label='涡量')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"结果已保存为: {save_path}")
    
    plt.show()
    plt.close(fig)

def visualize_time_series(predicted_states, time_series, nx=80, ny=60, save_path=None):
    """
    可视化时间序列预测结果
    """
    # 创建网格
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    # 选择几个关键时间点进行可视化
    num_plots = min(6, len(time_series))
    plot_indices = np.linspace(0, len(time_series)-1, num_plots, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, idx in enumerate(plot_indices):
        ax = axes[i]
        t = time_series[idx]
        
        # 计算涡量
        vort = compute_vorticity(predicted_states[:nx*ny, idx], predicted_states[nx*ny:, idx], nx, ny)
        vort_grid = vort.reshape(ny, nx)
        
        c = ax.contourf(X_grid, Y_grid, vort_grid, levels=50, cmap='viridis')
        ax.set_title(f't = {t:.1f}s')
        fig.colorbar(c, ax=ax)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"结果已保存为: {save_path}")
    
    plt.show()
    plt.close(fig)

def create_prediction_animation(predicted_states, X_grid, Y_grid, nx, ny, t_predict, dt, save_path):
    """
    创建预测动画
    
    参数:
    - predicted_states: 预测状态矩阵
    - X_grid, Y_grid: 网格坐标
    - nx, ny: 网格尺寸
    - t_predict: 预测时间序列
    - dt: 时间步长
    - save_path: 保存路径
    """
    print("创建预测动画...")
    from matplotlib.animation import FuncAnimation
    
    # 计算所有预测帧的全局色阶范围
    print("计算全局色阶范围...")
    all_vort_values = []
    for frame in range(len(t_predict)):
        u_pred = np.real(predicted_states[:nx*ny, frame]).reshape(ny, nx)
        dx = X_grid[0, 1] - X_grid[0, 0]
        dy = Y_grid[1, 0] - Y_grid[0, 0]
        dudy, dudx = np.gradient(u_pred, dy, dx)
        vort_pred = dudx.flatten().reshape(ny, nx)
        all_vort_values.append(vort_pred)
    
    # 计算全局最小值和最大值
    all_vort_array = np.array(all_vort_values)
    vmin_global = np.min(all_vort_array)
    vmax_global = np.max(all_vort_array)
    print(f"全局色阶范围: [{vmin_global:.4f}, {vmax_global:.4f}]")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # 初始化色条（只绘制一次）
    im = ax.contourf(X_grid, Y_grid, all_vort_values[0], levels=50, cmap='viridis', 
                     vmin=vmin_global, vmax=vmax_global)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('涡量')
    
    def update(frame):
        ax.clear()
        
        # 提取当前时刻的u分量（前一半是u分量）
        u_pred = np.real(predicted_states[:nx*ny, frame]).reshape(ny, nx)
        
        # 计算涡量
        dx = X_grid[0, 1] - X_grid[0, 0]
        dy = Y_grid[1, 0] - Y_grid[0, 0]
        dudy, dudx = np.gradient(u_pred, dy, dx)
        # 简化涡量计算（仅基于u分量）
        vort_pred = dudx.flatten().reshape(ny, nx)
        
        # 使用全局色阶范围绘制
        im = ax.contourf(X_grid, Y_grid, vort_pred, levels=50, cmap='viridis',
                        vmin=vmin_global, vmax=vmax_global)
        ax.set_title(f'DMD预测涡量场 t={t_predict[frame]*dt:.1f}s')
        
        return im,
    
    ani = FuncAnimation(fig, update, frames=len(t_predict), interval=100)
    
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer='pillow', fps=10)
        print(f"预测动画已保存为: {save_path}")
    except Exception as e:
        print(f"[ERROR] 预测动画保存失败: {e}")
    
    plt.close(fig)

# --------- 辅助误差计算函数 ---------
def compute_prediction_error_metrics(predicted_states, true_states):
    """
    计算每个预测时刻的误差（MSE、最大误差、MAE）
    参数：
    - predicted_states: 预测状态 (空间维度, 预测步数)
    - true_states: 真实状态 (空间维度, 预测步数)
    返回：
    - mse: 均方误差 (预测步数,)
    - max_err: 最大绝对误差 (预测步数,)
    - mae: 平均绝对误差 (预测步数,)
    """
    # 只取实部，避免复数警告
    pred = np.real(predicted_states)
    true = np.real(true_states)
    mse = np.mean((pred - true) ** 2, axis=0)
    max_err = np.max(np.abs(pred - true), axis=0)
    mae = np.mean(np.abs(pred - true), axis=0)
    return mse, max_err, mae

# --------- 辅助涡量计算函数 ---------
def compute_vorticity(u, v, nx, ny, x=None, y=None):
    """
    根据速度场计算涡量
    u, v: 一维数组，需能reshape为(ny, nx)
    nx, ny: 网格尺寸（必须提供）
    x, y: 网格坐标（可选，若需自定义dx, dy）
    返回: 涡量场一维数组
    """
    u_grid = np.real(u).reshape(ny, nx)
    v_grid = np.real(v).reshape(ny, nx)
    if x is not None and y is not None:
        dx = x[1] - x[0]
        dy = y[1] - y[0]
    else:
        dx = 1.0
        dy = 1.0
    dudy, dudx = np.gradient(u_grid, dy, dx)
    dvdy, dvdx = np.gradient(v_grid, dy, dx)
    return (dvdx - dudy).flatten()

# --------- 主流程 ---------
def main(generate_animation=False, predict_future=True, predict_steps=50, use_adaptive_dmd=True, 
         use_real_data=False, data_file=None, data_format='csv', dt=0.1, is_3d=False, dims_3d=None):
    # ======================
    # 第1部分：数据加载
    # ======================
    if use_real_data and data_file is not None:
        print("加载真实数据...")
        start_time = time.time()
        
        # 导入数据加载器
        from data_loader import RealDataLoader
        
        # 创建数据加载器（添加is_3d参数）
        loader = RealDataLoader(data_format=data_format, is_3d=is_3d)
        
        # 加载数据
        if data_format == 'csv':
            snapshots, spatial_coords, time_coords = loader.load_csv_data(data_file)
        elif data_format == 'hdf5':
            snapshots, spatial_coords, time_coords = loader.load_hdf5_data(data_file)
        elif data_format == 'numpy':
            snapshots, spatial_coords, time_coords = loader.load_numpy_data(data_file)
        else:
            print(f"不支持的数据格式: {data_format}")
            return
        
        if snapshots is None:
            print("数据加载失败")
            return
        
        # 验证数据
        is_valid, message = loader.validate_data(snapshots)
        if not is_valid:
            print(f"数据验证失败: {message}")
            return
        
        # 预处理数据
        snapshots, preprocessing_info = loader.preprocess_data(snapshots)
        
        # 设置网格参数
        if is_3d and dims_3d:
            nx, ny, nz = dims_3d
            print(f"三维网格尺寸: {nx} x {ny} x {nz}")
            spatial_points = nx * ny * nz
        else:
            nx = int(np.sqrt(snapshots.shape[0] // 2))
            ny = nx
            print(f"二维网格尺寸: {nx} x {ny}")
            spatial_points = nx * ny
        
        nt = snapshots.shape[1]
        
        print(f"数据加载完成! 耗时: {time.time()-start_time:.2f}s")
        print(f"快照矩阵尺寸: {snapshots.shape} = (空间维度 × 物理量数, 时间步数)")
        print(f"时间步数: {nt}")
        
    else:
        print("生成模拟流场数据...")
        start_time = time.time()

        # 参数设置
        Re = 5000  # 雷诺数
        if is_3d and dims_3d:
            nx, ny, nz = dims_3d
            print(f"三维网格尺寸: {nx} x {ny} x {nz}")
        else:
            nx, ny = 80, 60
            print(f"二维网格尺寸: {nx} x {ny}")
        nt = 600  # 时间步数
        dt = 0.1  # 时间步长
        cylinder_center = (20, 30)  # 圆柱中心位置
        cylinder_radius = 8  # 圆柱半径

        # 创建网格（物理空间用X_grid, Y_grid区分）
        x = np.linspace(0, 100, nx)
        y = np.linspace(0, 60, ny)
        X_grid, Y_grid = np.meshgrid(x, y)

        # 初始化流场 (u, v 分量)
        def initialize_flow(shape):
            u = np.ones(shape)  # x方向速度
            v = np.zeros(shape)  # y方向速度
            dist = np.sqrt((X_grid - cylinder_center[0])**2 + (Y_grid - cylinder_center[1])**2)
            u[dist < cylinder_radius] = 0
            v[dist < cylinder_radius] = 0
            return u, v

        # 简单的NS方程求解器
        def navier_stokes_solver(u, v, steps=nt):
            """简单的Navier-Stokes求解器，模拟圆柱绕流"""
            u_snapshots = np.zeros((nx*ny, steps))
            v_snapshots = np.zeros((nx*ny, steps))
            for n in range(steps):
                # 边界条件更新
                u[0, :] = 1.0  # 入口速度
                u[:, 0] = 0.0  # 上下壁面
                u[:, -1] = 0.0
                v[0, :] = 0.0
                v[:, 0] = 0.0
                v[:, -1] = 0.0
                # 简单的对流扩散（简化的NS方程）
                u_old = u.copy()
                v_old = v.copy()
                u[1:-1, 1:-1] = (u_old[1:-1, 1:-1] + 
                                 dt * (u_old[1:-1, 2:] - 2*u_old[1:-1, 1:-1] + u_old[1:-1, :-2]) / Re -
                                 dt * (u_old[2:, 1:-1] - u_old[:-2, 1:-1]) * 0.5)
                v[1:-1, 1:-1] = (v_old[1:-1, 1:-1] + 
                                 dt * (v_old[1:-1, 2:] - 2*v_old[1:-1, 1:-1] + v_old[1:-1, :-2]) / Re -
                                 dt * (v_old[2:, 1:-1] - v_old[:-2, 1:-1]) * 0.5)
                u_snapshots[:, n] = u.flatten()
                v_snapshots[:, n] = v.flatten()
            return u_snapshots, v_snapshots

        u0, v0 = initialize_flow((ny, nx))
        u_data, v_data = navier_stokes_solver(u0, v0)
        snapshots = np.vstack((u_data, v_data))  # 形状: (2*空间点数, 时间步数)
        print(f"数据生成完成! 耗时: {time.time()-start_time:.2f}s")
        print(f"快照矩阵尺寸: {snapshots.shape} = (空间维度 × 物理量数, 时间步数)")
    
    # 创建网格（用于可视化）
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)

    # ======================
    # 第2部分：执行DMD计算
    # ======================
    if use_adaptive_dmd:
        print("\n使用自适应DMD算法...")
        # 导入自适应DMD
        from adaptive_dmd import AdaptiveDMD
        from utils import plot_mode_selection_analysis, save_mode_selection_results, analyze_mode_selection_performance
        
        # 创建自适应DMD实例
        adaptive_dmd = AdaptiveDMD(cv_folds=5, regularization=0.0)
        
        # 拟合自适应DMD模型
        Phi, eigenvalues, b, r = adaptive_dmd.fit(snapshots, dt)
        
        # 保存模态选择结果
        save_mode_selection_results(
            adaptive_dmd.cv_scores, 
            adaptive_dmd.aic_scores, 
            adaptive_dmd.bic_scores, 
            adaptive_dmd.best_r,
            eigenvalues, b, Phi, RESULT_DIR
        )
        
        # 分析模态选择性能
        analyze_mode_selection_performance(
            adaptive_dmd.cv_scores,
            adaptive_dmd.aic_scores,
            adaptive_dmd.bic_scores,
            adaptive_dmd.best_r
        )
        
        # 可视化模态选择过程
        plot_path = os.path.join(RESULT_DIR, 'mode_selection_analysis.png')
        plot_mode_selection_analysis(
            adaptive_dmd.cv_scores,
            adaptive_dmd.aic_scores,
            adaptive_dmd.bic_scores,
            adaptive_dmd.best_r,
            plot_path
        )
        
        # 重构原始流场
        reconstructed = adaptive_dmd.reconstruct(nt)
        
    else:
        print("\n使用传统DMD算法...")
        start_time = time.time()
        # 1. 构建时间偏移矩阵
        X_dmd = snapshots[:, :-1]      # DMD输入快照
        X_prime_dmd = snapshots[:, 1:]  # DMD输出快照
        # 2. SVD分解
        U, s, Vt = svd(X_dmd, full_matrices=False)
        # 3. 基于能量累积选择模态数
        energy_ratio = np.cumsum(s) / np.sum(s)
        r = np.argmax(energy_ratio > 0.99) + 1  # 保留99%能量的模态
        print(f"原始SVD奇异值数: {len(s)}, 保留模态数: {r}")
        # 截断SVD结果
        Ur = U[:, :r]
        Sr = np.diag(s[:r])
        Vtr = Vt[:r, :]
        # 4. 计算投影矩阵
        A_tilde = Ur.T @ X_prime_dmd @ Vtr.T @ np.linalg.inv(Sr)
        # 5. 特征分解
        eigenvalues, W = eig(A_tilde)
        # 6. 计算DMD模态
        Phi = X_prime_dmd @ Vtr.T @ np.linalg.inv(Sr) @ W
        # 7. 计算初始幅值
        b = np.linalg.pinv(Phi) @ X_dmd[:, 0]
        print(f"DMD计算完成! 耗时: {time.time()-start_time:.2f}s")
        print(f"提取模态数: {r}")

        # 保存DMD模型
        save_dmd_model(Phi, eigenvalues, b, r, dt, RESULT_DIR)

        # 重建原始流场
        print("重建原始流场...")
        reconstructed = np.zeros_like(snapshots)
        time_dynamics = np.zeros((r, nt), dtype=np.complex128)
        for t in range(nt):
            time_dynamics[:, t] = b * np.power(eigenvalues, t)
        reconstructed = Phi @ time_dynamics
        print("重建完成!")



    # ======================
    # 第3部分：DMD预测
    # ======================
    if predict_future:
        if use_adaptive_dmd:
            predicted_states, t_predict = adaptive_dmd.predict(nt, predict_steps)
        else:
            predicted_states, time_dynamics, t_predict = predict_future_states(
                Phi, eigenvalues, b, nt, predict_steps, dt
            )
        # 保存预测结果
        save_prediction_results(predicted_states, time_dynamics, t_predict, RESULT_DIR)
        # 创建预测动画
        prediction_gif_path = os.path.join(ANIMATION_DIR, 'dmd_prediction.gif')
        create_prediction_animation(predicted_states, X_grid, Y_grid, nx, ny, t_predict, dt, prediction_gif_path)
        # 预测误差计算（与真实场对比）
        # 真实场：snapshots 的最后 predict_steps 帧
        if nt >= predict_steps:
            true_states = snapshots[:, -predict_steps:]
            pred_mse_curve, pred_maxerr_curve, pred_mae_curve = compute_prediction_error_metrics(predicted_states, true_states)
        else:
            pred_mse_curve, pred_maxerr_curve, pred_mae_curve = None, None, None
    else:
        pred_mse_curve, pred_maxerr_curve, pred_mae_curve = None, None, None
    
    # 重构误差计算（reconstructed vs snapshots）
    print("计算重构误差...")
    recon_mse_curve, recon_maxerr_curve, recon_mae_curve = compute_prediction_error_metrics(reconstructed, snapshots)
    
    # 如果是自适应DMD，添加模态选择结果到可视化
    if use_adaptive_dmd:
        print(f"自适应DMD最终模态数: {r}")
        print(f"交叉验证MSE: {adaptive_dmd.cv_scores[r-1]:.6f}")
        print(f"AIC最优模态数: {np.argmin(adaptive_dmd.aic_scores) + 1}")
        print(f"BIC最优模态数: {np.argmin(adaptive_dmd.bic_scores) + 1}")

    # ======================
    # 第4部分：结果分析与可视化
    # ======================
    print("\n结果可视化...")
    # 使用更大画布和constrained_layout，避免重叠
    if use_adaptive_dmd:
        fig, axes = plt.subplots(4, 4, figsize=(32, 24), constrained_layout=True)
    else:
        fig, axes = plt.subplots(3, 4, figsize=(32, 20), constrained_layout=True)
    # 原始流场（最后时间步）
    ax = axes[0, 0]
    vort_orig = compute_vorticity(np.real(snapshots[:nx*ny, -1]), np.real(snapshots[nx*ny:, -1]), nx, ny)
    vort_orig_grid = vort_orig.reshape(ny, nx)
    c0 = ax.contourf(X_grid, Y_grid, vort_orig_grid, levels=50, cmap='viridis')
    ax.set_title('原始涡量场 (t=T)')
    fig.colorbar(c0, ax=ax)
    # 重建流场（最后时间步）
    ax = axes[0, 1]
    vort_recon = compute_vorticity(np.real(reconstructed[:nx*ny, -1]), np.real(reconstructed[nx*ny:, -1]), nx, ny)
    vort_recon_grid = vort_recon.reshape(ny, nx)
    c1 = ax.contourf(X_grid, Y_grid, vort_recon_grid, levels=50, cmap='viridis')
    ax.set_title('重建涡量场 (t=T)')
    fig.colorbar(c1, ax=ax)
    # 误差场
    ax = axes[0, 2]
    error = np.abs(vort_recon_grid - vort_orig_grid)
    c2 = ax.contourf(X_grid, Y_grid, error, levels=50, cmap='hot')
    ax.set_title('重建误差')
    fig.colorbar(c2, ax=ax)
    # 预测未来时刻（如果启用预测）
    ax = axes[0, 3]
    if predict_future:
        vort_future = compute_vorticity(np.real(predicted_states[:nx*ny, -1]), np.real(predicted_states[nx*ny:, -1]), nx, ny)
        vort_future_grid = vort_future.reshape(ny, nx)
        c3 = ax.contourf(X_grid, Y_grid, vort_future_grid, levels=50, cmap='viridis')
        ax.set_title(f'预测涡量场 (t=T+{predict_steps*dt:.1f}s)')
        fig.colorbar(c3, ax=ax)
    else:
        vort_future = compute_vorticity(np.real(reconstructed[:nx*ny, -1]), np.real(reconstructed[nx*ny:, -1]), nx, ny)
        vort_future_grid = vort_future.reshape(ny, nx)
        c4 = ax.contourf(X_grid, Y_grid, vort_future_grid, levels=50, cmap='viridis')
        ax.set_title('重建涡量场 (t=T)')
        fig.colorbar(c4, ax=ax)
    # DMD模态频谱
    ax = axes[1, 0]
    freqs = np.log(eigenvalues).imag / (2 * np.pi * dt)
    growth_rates = np.log(eigenvalues).real / dt
    valid_modes = np.where(np.abs(freqs) < 0.5)
    sc = ax.scatter(np.real(freqs[valid_modes]), np.real(growth_rates[valid_modes]), c=np.abs(b[valid_modes]), cmap='viridis')
    fig.colorbar(sc, ax=ax, label='模态幅值')
    ax.set_xlabel('频率 (Hz)')
    ax.set_ylabel('增长率')
    ax.set_title('DMD模态频谱')
    ax.axhline(0, color='red', linestyle='--', alpha=0.5)
    # 能量分析
    ax = axes[1, 1]
    mode_energy = np.abs(b) * np.abs(Phi)
    total_energy = np.sum(mode_energy, axis=1)
    top_modes = np.argsort(-total_energy)[:5]
    ax.bar(range(1, 6), np.real(total_energy[top_modes]))
    ax.set_xlabel('模态索引')
    ax.set_ylabel('模态能量')
    ax.set_title('主导模态能量分布')
    # 重构误差曲线
    # 重构 Max Error
    ax = axes[1, 2]
    if recon_maxerr_curve is not None:
        ax.plot(range(1, len(recon_maxerr_curve)+1), np.real(recon_maxerr_curve), color='red')
        ax.set_xlabel('时间步')
        ax.set_ylabel('Max Error')
        ax.set_title('重构最大误差随时间变化')
    else:
        ax.text(0.5, 0.5, '无重构误差数据', ha='center', va='center')
    # 重构 MSE
    ax = axes[1, 3]
    if recon_mse_curve is not None:
        ax.plot(range(1, len(recon_mse_curve)+1), np.real(recon_mse_curve), color='purple')
        ax.set_xlabel('时间步')
        ax.set_ylabel('MSE')
        ax.set_title('重构均方误差(MSE)随时间变化')
    else:
        ax.text(0.5, 0.5, '无重构误差数据', ha='center', va='center')
    # 预测误差曲线
    # 预测 Max Error
    ax = axes[2, 0]
    if pred_maxerr_curve is not None:
        ax.plot(range(1, len(pred_maxerr_curve)+1), np.real(pred_maxerr_curve), color='g')
        ax.set_xlabel('预测步')
        ax.set_ylabel('Max Error')
        ax.set_title('预测最大误差随时间变化')
    else:
        ax.text(0.5, 0.5, '无预测误差数据', ha='center', va='center')
    # 预测 MSE
    ax = axes[2, 1]
    if pred_mse_curve is not None:
        ax.plot(range(1, len(pred_mse_curve)+1), np.real(pred_mse_curve), color='b')
        ax.set_xlabel('预测步')
        ax.set_ylabel('MSE')
        ax.set_title('预测均方误差(MSE)随时间变化')
    else:
        ax.text(0.5, 0.5, '无预测误差数据', ha='center', va='center')
    # 预测 MAE
    ax = axes[2, 2]
    if pred_mae_curve is not None:
        ax.plot(range(1, len(pred_mae_curve)+1), np.real(pred_mae_curve), color='orange')
        ax.set_xlabel('预测步')
        ax.set_ylabel('MAE')
        ax.set_title('预测平均绝对误差(MAE)随时间变化')
    else:
        ax.text(0.5, 0.5, '无预测误差数据', ha='center', va='center')
    # 重构 MAE
    ax = axes[2, 3]
    if recon_mae_curve is not None:
        ax.plot(range(1, len(recon_mae_curve)+1), np.real(recon_mae_curve), color='brown')
        ax.set_xlabel('时间步')
        ax.set_ylabel('MAE')
        ax.set_title('重构平均绝对误差(MAE)随时间变化')
    else:
        ax.text(0.5, 0.5, '无重构误差数据', ha='center', va='center')
    
    # 如果是自适应DMD，添加模态选择分析
    if use_adaptive_dmd:
        # 模态选择分析图
        ax = axes[3, 0]
        modes_range = range(1, len(adaptive_dmd.cv_scores) + 1)
        ax.plot(modes_range, adaptive_dmd.cv_scores, 'b-o', linewidth=2, markersize=6)
        ax.axvline(x=r, color='red', linestyle='--', alpha=0.7, label=f'选择模态数: {r}')
        ax.set_xlabel('模态数')
        ax.set_ylabel('交叉验证MSE')
        ax.set_title('自适应DMD模态选择')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # AIC分数
        ax = axes[3, 1]
        ax.plot(modes_range, adaptive_dmd.aic_scores, 'g-o', linewidth=2, markersize=6)
        aic_best = np.argmin(adaptive_dmd.aic_scores) + 1
        ax.axvline(x=aic_best, color='red', linestyle='--', alpha=0.7, label=f'AIC最优: {aic_best}')
        ax.set_xlabel('模态数')
        ax.set_ylabel('AIC分数')
        ax.set_title('AIC信息准则')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # BIC分数
        ax = axes[3, 2]
        ax.plot(modes_range, adaptive_dmd.bic_scores, 'm-o', linewidth=2, markersize=6)
        bic_best = np.argmin(adaptive_dmd.bic_scores) + 1
        ax.axvline(x=bic_best, color='red', linestyle='--', alpha=0.7, label=f'BIC最优: {bic_best}')
        ax.set_xlabel('模态数')
        ax.set_ylabel('BIC分数')
        ax.set_title('BIC信息准则')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 模态选择总结
        ax = axes[3, 3]
        ax.text(0.1, 0.8, f'最终选择模态数: {r}', fontsize=12, transform=ax.transAxes)
        ax.text(0.1, 0.7, f'交叉验证MSE: {adaptive_dmd.cv_scores[r-1]:.6f}', fontsize=12, transform=ax.transAxes)
        ax.text(0.1, 0.6, f'AIC最优模态数: {aic_best}', fontsize=12, transform=ax.transAxes)
        ax.text(0.1, 0.5, f'BIC最优模态数: {bic_best}', fontsize=12, transform=ax.transAxes)
        ax.text(0.1, 0.4, f'CV改善: {(adaptive_dmd.cv_scores[0] - adaptive_dmd.cv_scores[r-1])/adaptive_dmd.cv_scores[0]*100:.2f}%', fontsize=12, transform=ax.transAxes)
        ax.set_title('模态选择总结')
        ax.axis('off')
    
    # 保存和展示
    try:
        os.makedirs(RESULT_DIR, exist_ok=True)
        fig.savefig(IMG_PATH, dpi=300)
        print(f"结果已保存为 '{IMG_PATH}'")
    except Exception as e:
        print(f"[ERROR] 图片保存失败: {e}")
    plt.show()
    plt.close(fig)

    # 动画生成（可选）
    if generate_animation:
        create_animation(snapshots, reconstructed, X_grid, Y_grid, nx, ny, nt, dt)

# --------- 动画函数 ---------
def create_animation(snapshots, reconstructed, X_grid, Y_grid, nx, ny, nt, dt):
    print("创建动画...")
    from matplotlib.animation import FuncAnimation
    import shutil
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    def update(frame):
        ax1.clear()
        ax2.clear()
        vort_orig = (snapshots[:nx*ny, frame].reshape(ny, nx), snapshots[nx*ny:, frame].reshape(ny, nx))
        vort_orig_val = vort_orig[0]  # 只取u分量
        ax1.contourf(X_grid, Y_grid, vort_orig_val, levels=50, cmap='viridis')
        ax1.set_title(f'原始涡量 t={frame*dt:.1f}s')
        vort_recon = (np.real(reconstructed[:nx*ny, frame]).reshape(ny, nx), np.real(reconstructed[nx*ny:, frame]).reshape(ny, nx))
        vort_recon_val = vort_recon[0]
        ax2.contourf(X_grid, Y_grid, vort_recon_val, levels=50, cmap='viridis')
        ax2.set_title(f'重建涡量 t={frame*dt:.1f}s')
        return ax1, ax2
    ani = FuncAnimation(fig, update, frames=nt, interval=50)
    try:
        os.makedirs(ANIMATION_DIR, exist_ok=True)
        ani.save(GIF_PATH, writer='pillow', fps=20)
        print(f"动画已保存为 '{GIF_PATH}'")
    except Exception as e:
        print(f"[ERROR] 动画保存失败: {e}")
    plt.close(fig)

# --------- 程序入口 ---------
if __name__ == '__main__':
    # 可通过命令行参数控制是否生成动画和预测
    generate_animation = True
    predict_future = True
    predict_steps = 50
    
    # 新增：模型调用模式
    if len(sys.argv) > 1:
        if '--predict-mode' in sys.argv:
            # 模型调用模式
            import argparse
            parser = argparse.ArgumentParser(description='DMD模型预测')
            parser.add_argument('--predict-mode', type=int, choices=[1, 2], required=True,
                              help='预测模式: 1=单时间点, 2=时间序列')
            parser.add_argument('--time', type=float, default=10.0,
                              help='目标时间点 (模式1)')
            parser.add_argument('--start-time', type=float, default=0.0,
                              help='开始时间 (模式2)')
            parser.add_argument('--end-time', type=float, default=20.0,
                              help='结束时间 (模式2)')
            parser.add_argument('--num-steps', type=int, default=50,
                              help='时间步数 (模式2)')
            
            args = parser.parse_args()
            
            # 检查模型文件
            model_path = os.path.join(RESULT_DIR, 'dmd_model.npz')
            if not os.path.exists(model_path):
                print(f"[ERROR] 模型文件不存在: {model_path}")
                print("请先运行训练模式生成模型")
                sys.exit(1)
            
            # 加载模型
            Phi, eigenvalues, b, r, dt = load_dmd_model(model_path)
            if Phi is None:
                sys.exit(1)
            
            if args.predict_mode == 1:
                # 模式一：单时间点预测
                predicted_state = predict_single_time(Phi, eigenvalues, b, args.time, dt)
                visualize_single_prediction(predicted_state, target_time=args.time)
                
            elif args.predict_mode == 2:
                # 模式二：时间序列预测
                predicted_states, time_series = predict_time_series(
                    Phi, eigenvalues, b, args.start_time, args.end_time, args.num_steps, dt
                )
                visualize_time_series(predicted_states, time_series)
            
            sys.exit(0)
        
        # 原有的参数处理
        if '--animate' in sys.argv:
            generate_animation = True
        if '--no-predict' in sys.argv:
            predict_future = False
        if '--predict-steps' in sys.argv:
            idx = sys.argv.index('--predict-steps')
            if idx + 1 < len(sys.argv):
                predict_steps = int(sys.argv[idx + 1])
    
    # 训练模式
    print("=== DMD模型训练模式 ===")
    print("使用方法:")
    print("  训练模式: python demo.py")
    print("  自适应DMD模式: python demo.py --adaptive")
    print("  传统DMD模式: python demo.py --traditional")
    print("  真实数据模式: python demo.py --real-data <数据文件路径> --format <数据格式>")
    print("  预测模式1: python demo.py --predict-mode 1 --time 15.0")
    print("  预测模式2: python demo.py --predict-mode 2 --start-time 0 --end-time 30 --num-steps 100")
    print()
    print("数据格式支持:")
    print("  - CSV: 逗号分隔值文件")
    print("  - HDF5: HDF5格式文件")
    print("  - NumPy: .npy或.npz文件")
    print()
    
    # 解析命令行参数
    use_adaptive = True
    use_real_data = False
    data_file = None
    data_format = 'csv'
    dt = 0.1
    
    if '--traditional' in sys.argv:
        use_adaptive = False
    elif '--adaptive' in sys.argv:
        use_adaptive = True
    
    # 检查真实数据参数
    if '--real-data' in sys.argv:
        idx = sys.argv.index('--real-data')
        if idx + 1 < len(sys.argv):
            use_real_data = True
            data_file = sys.argv[idx + 1]
    
    if '--format' in sys.argv:
        idx = sys.argv.index('--format')
        if idx + 1 < len(sys.argv):
            data_format = sys.argv[idx + 1]
    
    if '--dt' in sys.argv:
        idx = sys.argv.index('--dt')
        if idx + 1 < len(sys.argv):
            dt = float(sys.argv[idx + 1])
    
    # 新增三维参数
    is_3d = False
    dims_3d = None
    
    if '--3d' in sys.argv:
        is_3d = True
    if '--dims' in sys.argv:
        idx = sys.argv.index('--dims')
        if idx + 1 < len(sys.argv):
            dims_3d = tuple(map(int, sys.argv[idx+1].split(',')))
            if len(dims_3d) != 3:
                print("错误: 三维网格尺寸需要三个值 (nx,ny,nz)")
                sys.exit(1)
    
    main(generate_animation=generate_animation, predict_future=predict_future, predict_steps=predict_steps, 
         use_adaptive_dmd=use_adaptive, use_real_data=use_real_data, data_file=data_file, 
         data_format=data_format, dt=dt, is_3d=is_3d, dims_3d=dims_3d)
