import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import Rbf, RegularGridInterpolator
from matplotlib.animation import FuncAnimation
from matplotlib import cm
from IPython.display import HTML
import time
import warnings
import os
import pandas as pd
from pyDOE2 import lhs
# 忽略matplotlib的字体警告
warnings.filterwarnings("ignore", category=UserWarning)

# 设置matplotlib参数
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
plt.rcParams['mathtext.fontset'] = 'cm'  # 设置数学字体

# 设置随机种子确保可重复性
np.random.seed(42)

# ===========================================
# 1. 定义参数空间和时间范围
# ===========================================
# 物理参数范围
param_ranges = {
    'viscosity': [0.01, 0.1],    # 粘度范围 (Pa·s)
    'velocity': [0.5, 2.0],      # 流入速度 (m/s)
    'temperature': [293, 373]   # 温度 (K)
}

# 时间范围
t_start = 0.0    # 开始时间 (s)
t_end = 10.0     # 结束时间 (s)
n_timesteps = 50  # 时间步数

# ===========================================
# 2. 拉丁超立方采样 (LHS) - 生成训练参数
# ===========================================
def latin_hypercube_sampling(n_samples, param_ranges):
    """
    生成拉丁超立方样本
    :param n_samples: 样本数量
    :param param_ranges: 参数字典 {参数名: [min, max]}
    :return: 采样点字典列表
    """
    param_names = list(param_ranges.keys())
    n_params = len(param_names)
    
    # 创建参数数组
    samples = np.zeros((n_samples, n_params))
    param_mins = np.array([param_ranges[name][0] for name in param_names])
    param_maxs = np.array([param_ranges[name][1] for name in param_names])
    
    for i in range(n_params):
        interval = np.linspace(0, 1, n_samples + 1)
        rand_points = np.random.uniform(interval[:-1], interval[1:], n_samples)
        samples[:, i] = np.random.permutation(rand_points)
    
    # 缩放到实际参数范围
    samples = param_mins + samples * (param_maxs - param_mins)
    
    # 转换为字典列表
    param_samples = []
    for i in range(n_samples):
        param_dict = {}
        for j, name in enumerate(param_names):
            param_dict[name] = samples[i, j]
        param_samples.append(param_dict)
    
    return param_samples, param_names

# 生成训练样本
n_train_samples = 50  # 每种参数组合运行一次仿真
train_params, param_names = latin_hypercube_sampling(n_train_samples, param_ranges)

# print("train_params:", train_params)
# print("param_names:", param_names)

# ===========================================
# 3. 定义物理场和仿真函数 (随时间变化+参数依赖)
# ===========================================
def full_order_model(params, t, n_points=40):
    """
    参数化和时间依赖的物理场模型 (替代真实CFD/FEM模拟)
    :param params: 参数字典 {'viscosity': v, 'velocity': u, 'temperature': T}
    :param t: 当前时间 (s)
    :param n_points: 网格尺寸
    :return: 物理场
    """
    # 从参数中提取值
    visc = params['viscosity']
    vel = params['velocity']
    temp = params['temperature']
    
    # 创建空间网格 (2D)
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.linspace(0, 2*np.pi, n_points)
    X, Y = np.meshgrid(x, y)
    
    # 涡流强度与粘度负相关
    vortex_strength = 1.0 / (visc * 50)
    
    # 涡流位置取决于时间
    vortex_x = 2*np.pi * (0.5 + 0.3*np.sin(0.8*t))
    vortex_y = np.pi * (0.7 + 0.3*np.cos(0.6*t))
    
    # 涡流场
    vortex = vortex_strength * np.exp(-((X - vortex_x)**2 + (Y - vortex_y)**2)/0.5)
    
    # 流速场 - 与速度参数成正比
    flow = vel * (0.5 + 0.5*np.sin(0.3*X) * np.cos(0.2*Y))
    
    # 温度场 - 与温度参数相关
    norm_temp = (temp - 293) / 80  # 归一化
    temp_field = norm_temp * (0.5*np.sin(0.5*X + 0.3*t) + 0.3*np.cos(0.4*Y - 0.2*t))
    
    # 边界效应 - 粘度相关
    boundary_effect = np.minimum(np.exp(-0.1*visc*X), np.exp(-0.1*visc*(4*np.pi - X)))
    
    # 组合物理场
    field = (vortex * flow) + temp_field + boundary_effect
    
    # 添加噪声模拟实际仿真
    field += 0.1 * np.random.randn(n_points, n_points)
    
    return field

# ===========================================
# 4. 收集训练快照 (参数+时间)
# ===========================================
def main():
    print("参数样本示例:")
    for i in range(min(3, n_train_samples)):
        print(f"样本{i+1}: {train_params[i]}")

    print("\n开始收集训练快照...")
    n_points = 40  # 空间网格点数
    n_total_snapshots = n_train_samples * n_timesteps

    # 初始化快照列表
    snapshots = []
    snapshot_params = []  # 存储每个快照对应的参数和时间
    snapshot_times = []

    # 为每个参数组合在不同时间点生成物理场
    start_time = time.time()
    for i, params in enumerate(train_params):
        print(f"处理参数组合 {i+1}/{n_train_samples}: {params}")
        time_points = np.linspace(t_start, t_end, n_timesteps)
        for t in time_points:
            field = full_order_model(params, t, n_points)
            snapshot_vector = field.flatten()
            snapshots.append(snapshot_vector)
            snapshot_params.append([params['viscosity'], params['velocity'], params['temperature'], t])
            snapshot_times.append(t)
    print('field:', field)
    snapshot_matrix = np.array(snapshots).T
    # 计算全局均场
    mean_field = np.mean(snapshot_matrix, axis=1, keepdims=True)
    # 脉动场快照
    fluctuation_matrix = snapshot_matrix - mean_field
    print(f"快照矩阵形状: {snapshot_matrix.shape} (自由度数 x 快照数)")
    snapshot_params = np.array(snapshot_params)
    snapshot_times = np.array(snapshot_times)
    print("snapshot_params:", snapshot_params)
    print("snapshot_times:", snapshot_times)
    print(f"快照收集完成! 耗时: {time.time()-start_time:.2f}秒")

    # ===========================================
    # 5. POD分解 (奇异值分解SVD)
    # ===========================================
    print("\n执行POD分解...")
    start_time = time.time()
    U, s, VT = np.linalg.svd(fluctuation_matrix, full_matrices=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    trunc_threshold = 0.999
    n_modes = np.argmax(energy >= trunc_threshold) + 1
    print(f"总快照数: {snapshot_matrix.shape[1]}, 截断模态数: {n_modes} (能量占比: {energy[n_modes-1]:.4f})")
    pod_modes = U[:, :n_modes]
    print(f"POD分解完成! 耗时: {time.time()-start_time:.2f}秒")

    # ===========================================
    # 6. 计算POD系数的时间序列
    # ===========================================
    print("\n计算POD系数...")
    pod_coeffs = pod_modes.T @ snapshot_matrix
    print(f"POD系数矩阵形状: {pod_coeffs.shape} (模态数 x 快照数)")

    # ===========================================
    # 7. 构建参数到POD系数的映射模型 (RBF插值)
    # ===========================================
    print("\n构建参数-POD系数映射模型...")
    start_time = time.time()
    param_dim = len(param_names) + 1  # 增加时间维度
    rbf_interpolators = []
    param_mins = np.min(snapshot_params, axis=0)
    param_maxs = np.max(snapshot_params, axis=0)
    normalized_params = (snapshot_params - param_mins) / (param_maxs - param_mins)
    for i in range(n_modes):
        coeffs = pod_coeffs[i, :]
        rbf = Rbf(normalized_params[:, 0], normalized_params[:, 1], 
                  normalized_params[:, 2], normalized_params[:, 3], coeffs, function='thin_plate')
        rbf_interpolators.append(rbf)
        print(f"模态 {i+1}/{n_modes} 插值器已创建", end='\r')
    print(f"\n所有插值器创建完成! 耗时: {time.time()-start_time:.2f}秒")

    rom = ReducedOrderModel(pod_modes, rbf_interpolators, param_mins, param_maxs, mean_field)

    # ===========================================
    # 9. 测试预测性能
    # ===========================================
    test_params = {
        'viscosity': 0.045,
        'velocity': 1.25,
        'temperature': 330
    }
    test_time = 4.5
    print("\n运行全阶模型进行对比...")
    start_time = time.time()
    true_field = full_order_model(test_params, test_time, n_points)
    print(f"全阶模型计算耗时: {time.time()-start_time:.2f}秒")
    print("运行降阶模型预测...")
    start_time = time.time()
    pred_field = rom.predict(test_params, test_time, shape=(n_points, n_points))
    print(f"降阶模型预测耗时: {time.time()-start_time:.4f}秒")
    rel_error = np.linalg.norm(true_field - pred_field) / np.linalg.norm(true_field)
    print(f"相对误差: {rel_error:.6f}")

    # ===========================================
    # 10. 结果可视化
    # ===========================================
    def plot_comparison(true_field, pred_field, params, t):
        fig, axs = plt.subplots(1, 3, figsize=(18, 5))
        
        # 绘图参数
        vmin = min(true_field.min(), pred_field.min())
        vmax = max(true_field.max(), pred_field.max())
        
        # 真实场
        im1 = axs[0].imshow(true_field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
        axs[0].set_title(f"全阶模型\n粘度: {params['viscosity']:.3f}, 速度: {params['velocity']:.2f}\n温度: {params['temperature']:.1f}K, 时间: {t:.1f}s")
        plt.colorbar(im1, ax=axs[0])
        
        # 预测场
        im2 = axs[1].imshow(pred_field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
        axs[1].set_title(f"降阶模型预测\n模态数: {n_modes}")
        plt.colorbar(im2, ax=axs[1])
        
        # 误差场
        error = np.abs(true_field - pred_field)
        im3 = axs[2].imshow(error, cmap='viridis', origin='lower')
        axs[2].set_title(f"绝对误差\n最大误差: {error.max():.4f}")
        plt.colorbar(im3, ax=axs[2])
        
        plt.tight_layout()
        plt.show()

    # 绘制对比图
    plot_comparison(true_field, pred_field, test_params, test_time)

    # ===========================================
    # 11. 创建参数扫描动画
    # ===========================================
    def create_parameter_sweep_animation(param_name, values, fixed_params, fixed_time):
        """
        创建参数扫描动画
        :param param_name: 变化的参数名
        :param values: 参数值列表
        :param fixed_params: 固定参数
        :param fixed_time: 固定时间
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 获取初始场
        params = fixed_params.copy()
        params[param_name] = values[0]
        field = rom.predict(params, fixed_time, shape=(n_points, n_points))
        
        # 绘图参数
        vmin = np.min(field) * 0.95
        vmax = np.max(field) * 1.05
        
        # 创建初始图像
        im = ax.imshow(field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax)
        title = ax.set_title(f"{param_name}={values[0]:.3f}", fontsize=14)
        
        # 动画更新函数
        def update(frame):
            params = fixed_params.copy()
            params[param_name] = values[frame]
            field = rom.predict(params, fixed_time, shape=(n_points, n_points))
            im.set_data(field)
            title.set_text(f"{param_name}={values[frame]:.3f}\n速度: {fixed_params['velocity']:.2f}, 温度: {fixed_params['temperature']:.1f}K, 时间: {fixed_time:.1f}s")
            return im, title
        
        # 创建动画
        ani = FuncAnimation(fig, update, frames=len(values), interval=200, blit=True)
        
        plt.close()
        return ani

    # 粘度扫描参数
    viscosity_values = np.linspace(0.02, 0.08, 20)
    fixed_params = {'velocity': 1.5, 'temperature': 320}
    fixed_time = 3.0

    # 创建动画
    print("\n创建粘度参数扫描动画...")
    visc_ani = create_parameter_sweep_animation('viscosity', viscosity_values, fixed_params, fixed_time)

    # 显示动画
    HTML(visc_ani.to_html5_video())

    # 创建时间演变动画
    def create_time_evolution_animation(params, time_values):
        """
        创建时间演变动画
        :param params: 固定参数
        :param time_values: 时间序列
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 获取初始场
        field = rom.predict(params, time_values[0], shape=(n_points, n_points))
        
        # 绘图参数
        vmin = np.min(field) * 0.95
        vmax = np.max(field) * 1.05
        
        # 创建初始图像
        im = ax.imshow(field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax)
        title = ax.set_title(f"时间: {time_values[0]:.1f}s", fontsize=14)
        
        # 动画更新函数
        def update(frame):
            field = rom.predict(params, time_values[frame], shape=(n_points, n_points))
            im.set_data(field)
            title.set_text(f"时间: {time_values[frame]:.1f}s\n粘度: {params['viscosity']:.3f}, 速度: {params['velocity']:.2f}, 温度: {params['temperature']:.1f}K")
            return im, title
        
        # 创建动画
        ani = FuncAnimation(fig, update, frames=len(time_values), interval=200, blit=True)
        
        plt.close()
        return ani

    # 时间序列参数
    time_values = np.linspace(0, 10, 50)
    fixed_params = {'viscosity': 0.035, 'velocity': 1.8, 'temperature': 340}

    # 创建时间动画
    print("\n创建时间演变动画...")
    time_ani = create_time_evolution_animation(fixed_params, time_values)

    # 显示动画
    HTML(time_ani.to_html5_video())

    # ===========================================
    # 12. 参数空间响应面可视化
    # ===========================================
    def plot_response_surface(param1, param2, fixed_values, fixed_time):
        """
        绘制参数响应面
        :param param1: x轴参数
        :param param2: y轴参数
        :param fixed_values: 其他固定参数值
        :param fixed_time: 固定时间
        """
        # 创建参数网格
        p1_values = np.linspace(param_ranges[param1][0], param_ranges[param1][1], 30)
        p2_values = np.linspace(param_ranges[param2][0], param_ranges[param2][1], 30)
        P1, P2 = np.meshgrid(p1_values, p2_values)
        
        # 初始化结果矩阵
        results = np.zeros_like(P1)
        
        # 计算每个点
        print(f"\n计算{param1}和{param2}的响应面...")
        start_time = time.time()
        for i in range(len(p1_values)):
            for j in range(len(p2_values)):
                params = fixed_values.copy()
                params[param1] = P1[i, j]
                params[param2] = P2[i, j]
                
                field = rom.predict(params, fixed_time, shape=(n_points, n_points))
                
                # 使用场的一个特征作为指标(平均最大值)
                results[j, i] = np.mean(np.max(field, axis=1))
        
        print(f"响应面计算完成! 耗时: {time.time()-start_time:.2f}秒")
        
        # 绘制响应面
        plt.figure(figsize=(10, 8))
        contour = plt.contourf(P1, P2, results, 100, cmap='viridis')
        plt.colorbar(contour, label='场强度')
        plt.xlabel(param1)
        plt.ylabel(param2)
        plt.title(f'{param1} vs {param2} 响应面 (时间: {fixed_time:.1f}s)')
        plt.show()

    # 绘制粘度与速度响应面
    plot_response_surface('viscosity', 'velocity', 
                          fixed_values={'temperature': 300}, 
                          fixed_time=6.0)

    # 绘制速度与温度响应面
    plot_response_surface('velocity', 'temperature', 
                          fixed_values={'viscosity': 0.06}, 
                          fixed_time=3.5)

    def create_pod_model(data, energy_threshold=0.9999):
        """
        创建POD降维模型
        :param data: 训练数据矩阵 (空间点数 × 快照数)
        :param energy_threshold: 能量阈值
        :return: (pod_basis, s, VT, n_modes, pod_coeffs)
        """
        try:
            # 执行SVD分解
            U, s, VT = np.linalg.svd(data, full_matrices=False)
            
            # 计算能量占比
            energy = np.cumsum(s**2) / np.sum(s**2)
            
            # 根据能量阈值选择模态数
            n_modes = np.argmax(energy >= energy_threshold) + 1
            
            # 构建POD基函数
            pod_basis = U[:, :n_modes]
            
            # 计算POD系数
            pod_coeffs = pod_basis.T @ data
            
            return pod_basis, s, VT, n_modes, pod_coeffs
        except Exception as e:
            print(f"创建POD模型时出错: {e}")
            return None, None, None, None, None

def save_pod_model(pod_basis, s, pod_coeffs, snapshot_params, max_val=None, n_modes=None, file_name='pod_model.npz'):
    """
    保存POD降阶模型
    
    参数:
    pod_basis: POD基函数
    s: 奇异值
    pod_coeffs: POD系数
    snapshot_params: 训练快照对应的参数和时间
    max_val: 归一化因子
    n_modes: 使用的模态数
    file_name: 保存的文件名
    """
    save_dir = os.path.join("heat_sample", "POD_WENTAI", "models")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, file_name)
    
    try:
        np.savez(save_path,
                    pod_basis=pod_basis,
                    singular_values=s,
                    pod_coeffs=pod_coeffs,
                    snapshot_params=snapshot_params,
                    max_val=max_val if max_val is not None else 1.0,
                    n_modes=n_modes if n_modes is not None else pod_basis.shape[1])
        print(f"POD模型已保存到: {save_path}")
        print(f"模型绝对路径: {os.path.abspath(save_path)}")
    except Exception as e:
        print(f"保存POD模型时出错: {e}")

def predict_with_pod(params, t, pod_basis, pod_coeffs, snapshot_params, max_val=1.0, n_modes=None):
    """
    使用POD模型进行预测
    
    参数:
    params: 输入参数字典
    t: 时间点
    pod_basis: POD基函数
    pod_coeffs: 训练数据的POD系数
    snapshot_params: 训练快照对应的参数和时间
    max_val: 归一化因子
    n_modes: 使用的模态数
    
    返回:
    predicted_field: 预测的物理场
    """
    try:
        # 构造输入参数向量
        param_vector = np.array([
            params['viscosity'],
            params['velocity'],
            params['temperature'],
            t
        ])
        
        # 找到最近的k个训练样本
        k = 4  # 使用4个最近邻
        distances = np.linalg.norm(snapshot_params - param_vector, axis=1)
        nearest_indices = np.argsort(distances)[:k]
        
        # 基于距离的权重
        weights = 1 / (distances[nearest_indices] + 1e-10)
        weights = weights / np.sum(weights)
        
        # 插值计算POD系数
        interpolated_coeffs = np.zeros(n_modes)
        for idx, weight in zip(nearest_indices, weights):
            interpolated_coeffs += weight * pod_coeffs[:n_modes, idx]
        
        # 重构物理场
        predicted_field = (pod_basis[:, :n_modes] @ interpolated_coeffs) * max_val
        
        return predicted_field.reshape(40, 40)  # 假设场的形状是40x40
        
    except Exception as e:
        print(f"POD预测时出错: {e}")
        return None

def load_data(csv_file):
    """
    从CSV文件读取数据
    :param csv_file: CSV文件路径
    :return: numpy数组，包含从第4列开始的数值数据
    """
    try:
        # 使用pandas读取CSV文件
        df = pd.read_csv(csv_file)
        # 从第4列开始获取数值数据
        data = df.iloc[:, 3:].values[:, 3:]  # shape: [1206, N]，去掉前三列坐标
        return data
    except Exception as e:
        print(f"读取数据时出错: {e}")
        return None

def normalize_data(data):
    """
    数据归一化处理
    :param data: 需要归一化的数据数组
    :return: (normalized_data, max_val)
    """
    try:
        max_val = np.max(np.abs(data))
        normalized_data = data / max_val
        return normalized_data, max_val
    except Exception as e:
        print(f"数据归一化时出错: {e}")
        return None, None

def plot_pod_analysis(s, n_modes, dataset_name):
    """
    绘制POD分析结果图表
    :param s: 奇异值数组
    :param n_modes: 选择的模态数
    :param dataset_name: 数据集名称
    """
    try:
        # 创建保存目录
        save_dir = os.path.join("heat_sample", "POD_WENTAI", "pic")
        os.makedirs(save_dir, exist_ok=True)
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 奇异值衰减曲线
        ax1.semilogy(range(1, len(s) + 1), s, 'b-', label='奇异值')
        ax1.axvline(n_modes, color='r', linestyle='--', label=f'截断位置 (n={n_modes})')
        ax1.set_xlabel('模态序号')
        ax1.set_ylabel('奇异值')
        ax1.set_title('奇异值衰减曲线')
        ax1.legend()
        ax1.grid(True)
        
        # 能量分布图
        energy = np.cumsum(s**2) / np.sum(s**2)
        ax2.plot(range(1, len(s) + 1), energy, 'g-', label='累积能量')
        ax2.axhline(energy[n_modes-1], color='r', linestyle='--', 
                    label=f'能量阈值 ({energy[n_modes-1]:.4f})')
        ax2.set_xlabel('模态序号')
        ax2.set_ylabel('累积能量占比')
        ax2.set_title('能量分布')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(save_dir, f'{dataset_name}_LHS_POD分析.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"分析图表已保存到: {save_path}")
    except Exception as e:
        print(f"绘制POD分析图表时出错: {e}")

# ===========================================
# 使用真实数据训练POD/ROM模型
# ===========================================
def train_with_real_data():
    """使用真实数据训练POD/ROM模型"""
    import pandas as pd
    import glob
    import re
    
    print("=== 开始使用真实数据训练POD/ROM模型 ===")
    
    # 1. 加载真实数据
    print("1. 加载真实数据...")
    snapshots = []
    snapshot_params = []
    
    # 查找数据文件
    csv_glob = os.path.abspath('heat_sample/POD_WENTAI/双输入参数瞬态数据/csv/*.csv')
    txt_glob = os.path.abspath('heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/*.txt')
    csv_files = glob.glob(csv_glob)
    txt_files = glob.glob(txt_glob)
    
    if not csv_files or not txt_files:
        print("错误: 未找到数据文件")
        print("当前工作目录:", os.getcwd())
        print("csv查找绝对路径:", csv_glob)
        print("txt查找绝对路径:", txt_glob)
        return None, None
    
    print(f"找到 {len(csv_files)} 个CSV文件和 {len(txt_files)} 个TXT文件")
    
    def parse_param_list(param_line, power_value):
        """解析参数列表"""
        pattern = r'V0=([0-9.]+),T \(K\) @ t=([0-9.]+)'
        matches = re.findall(pattern, param_line)
        param_list = []
        for V0, t in matches:
            param_list.append([power_value, float(V0), float(t)])
        return param_list
    
    
    # 处理每个文件对
    for csv_file, txt_file in zip(csv_files, txt_files):
        print(f"处理文件: {csv_file}")
        
        # 提取功率值
        power_matches = re.findall(r'(\d+)', csv_file)
        if power_matches:
            power_value = float(power_matches[-1])
        else:
            print(f"警告: 文件名中未找到功率数值: {csv_file}")
            continue
        
        # 读取参数顺序
        try:
            with open(txt_file, encoding='utf-8') as f:
                lines = f.readlines()
            param_line = lines[8]  # 第9行
            param_list = parse_param_list(param_line, power_value)
            
            # 读取数据
            data = pd.read_csv(csv_file, header=None).values[:, 3:]  # shape: [1206, N]，去掉前三列坐标
            # 修正：保证快照数和参数数一致
            if data.shape[1] != len(param_list):
                print(f"警告: {csv_file} 快照数({data.shape[1]}) 与参数数({len(param_list)}) 不一致，仅取最小值部分")
                min_len = min(data.shape[1], len(param_list))
                data = data[:, :min_len]
                param_list = param_list[:min_len]
            snapshots.append(data)
            snapshot_params.extend(param_list)
            
        except Exception as e:
            print(f"错误: 处理文件 {csv_file} 时出错: {e}")
            continue
    
    if not snapshots:
        print("错误: 没有成功加载任何数据")
        return None, None
    
    # 合并所有快照
    snapshots_matrix = np.hstack(snapshots)  # shape: [1206, 总快照数]
    # 计算全局均场
    mean_field = np.mean(snapshots_matrix, axis=1, keepdims=True)
    # 脉动场快照
    fluctuation_matrix = snapshots_matrix - mean_field
    snapshot_params = np.array(snapshot_params)  # shape: [总快照数, 3]
    
    print(f"数据加载完成:")
    print(f"  快照矩阵形状: {snapshots_matrix.shape}")
    print(f"  参数矩阵形状: {snapshot_params.shape}")
    print(f"  参数范围:")
    print(f"    功率: [{snapshot_params[:, 0].min():.0f}, {snapshot_params[:, 0].max():.0f}]")
    print(f"    V0: [{snapshot_params[:, 1].min():.3f}, {snapshot_params[:, 1].max():.3f}]")
    print(f"    时间: [{snapshot_params[:, 2].min():.3f}, {snapshot_params[:, 2].max():.3f}]")
    
    # 2. POD分解
    print("\n2. 执行POD分解...")
    start_time = time.time()
    
    # 使用截断SVD加速计算
    U, s, VT = np.linalg.svd(fluctuation_matrix, full_matrices=False)
    
    # 计算能量累积比例
    energy = np.cumsum(s**2) / np.sum(s**2)
    
    # 设置截断阈值 (99.9%能量)
    trunc_threshold = 0.999
    n_modes = np.argmax(energy >= trunc_threshold) + 1
    
    print(f"总快照数: {snapshots_matrix.shape[1]}, 截断模态数: {n_modes} (能量占比: {energy[n_modes-1]:.4f})")
    
    # 提取主要模态
    pod_modes = U[:, :n_modes]
    
    print(f"POD分解完成! 耗时: {time.time()-start_time:.2f}秒")
    
    # 3. 计算POD系数
    print("\n3. 计算POD系数...")
    pod_coeffs = pod_modes.T @ snapshots_matrix
    print(f"POD系数矩阵形状: {pod_coeffs.shape} (模态数 x 快照数)")
    
    # 4. 构建参数到POD系数的映射模型 (RBF插值)
    print("\n4. 构建参数-POD系数映射模型...")
    start_time = time.time()
    
    # 参数维度: 功率, V0, 时间
    param_dim = 3
    
    # 存储每个模态的插值器
    rbf_interpolators = []
    
    # 归一化参数 (0-1范围)
    param_mins = np.min(snapshot_params, axis=0)
    param_maxs = np.max(snapshot_params, axis=0)
    normalized_params = (snapshot_params - param_mins) / (param_maxs - param_mins)
    
    # 为每个POD模式创建插值器
    for i in range(n_modes):
        # 获取当前模态的所有系数
        coeffs = pod_coeffs[i, :]
        
        # 创建RBF插值器 (输入: 功率, V0, 时间)
        rbf = Rbf(normalized_params[:, 0], normalized_params[:, 1], 
                    normalized_params[:, 2], coeffs, function='thin_plate')
        
        rbf_interpolators.append(rbf)
        print(f"模态 {i+1}/{n_modes} 插值器已创建", end='\r')
    
    print(f"\n所有插值器创建完成! 耗时: {time.time()-start_time:.2f}秒")
    
    # 5. 创建降阶模型预测器
    print("\n5. 创建降阶模型预测器...")
    rom = RealDataReducedOrderModel(pod_modes, rbf_interpolators, param_mins, param_maxs, mean_field)
    
    # 6. 保存模型
    print("\n6. 保存模型...")
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # 保存模型数据
    model_data = {
        'pod_modes': pod_modes,
        'rbf_interpolators': rbf_interpolators,
        'param_mins': param_mins,
        'param_maxs': param_maxs,
        'n_modes': n_modes,
        'energy_ratio': energy[:n_modes],
        'singular_values': s[:n_modes],
        'param_ranges': {
            'power': [param_mins[0], param_maxs[0]],
            'V0': [param_mins[1], param_maxs[1]],
            'time': [param_mins[2], param_maxs[2]]
        },
        'mean_field': mean_field
    }
    
    model_path = os.path.join(model_dir, "real_data_rbf_rom_model.pkl")
    import joblib
    joblib.dump(model_data, model_path)
    
    print(f"模型已保存到: {model_path}")
    print(f"模型绝对路径: {os.path.abspath(model_path)}")
    
    # 7. 模型验证
    print("\n7. 模型验证...")
    
    # 选择一些测试参数
    test_indices = np.random.choice(len(snapshot_params), min(10, len(snapshot_params)), replace=False)
    
    total_mse = 0.0
    for idx in test_indices:
        test_params = snapshot_params[idx]
        true_field = snapshots_matrix[:, idx]
        
        # 转换为字典格式
        param_dict = {
            'power': test_params[0],
            'V0': test_params[1],
            'time': test_params[2]
        }
        
        # 预测
        pred_field = rom.predict(param_dict)
        
        # 计算误差
        mse = np.mean((pred_field - true_field) ** 2)
        total_mse += mse
        
        print(f"  测试样本 {idx}: MSE = {mse:.6f}")
    
    avg_mse = total_mse / len(test_indices)
    print(f"  平均MSE: {avg_mse:.6f}")
    
    return rom, model_data

class RealDataReducedOrderModel:
    """
    真实数据降阶模型预测器
    """
    def __init__(self, pod_modes, rbf_interpolators, param_mins, param_maxs, mean_field=None):
        self.pod_modes = pod_modes
        self.rbf_interpolators = rbf_interpolators
        self.param_mins = param_mins
        self.param_maxs = param_maxs
        self.n_modes = len(rbf_interpolators)
        if mean_field is None:
            self.mean_field = 0
        else:
            self.mean_field = mean_field
    def predict(self, params_dict):
        """
        预测指定参数的物理场
        :param params_dict: 参数字典 {'power': p, 'V0': v, 'time': t}
        :return: 预测的物理场 (1206维向量)
        """
        # 创建输入向量 (功率, V0, 时间)
        input_vector = [
            params_dict['power'], 
            params_dict['V0'], 
            params_dict['time']
        ]
        # 归一化输入
        normalized_input = (np.array(input_vector) - self.param_mins) / (self.param_maxs - self.param_mins)
        # 预测所有模态的系数
        pred_coeffs = np.array([
            interp(
                normalized_input[0], 
                normalized_input[1], 
                normalized_input[2]
            )
            for interp in self.rbf_interpolators
        ])
        # 重构脉动场
        reconstructed_vector = self.pod_modes @ pred_coeffs
        # 加回均场
        if isinstance(self.mean_field, np.ndarray):
            reconstructed_vector = reconstructed_vector + self.mean_field.flatten()
        return reconstructed_vector

def predict_with_real_data_model(params_dict, model_path="models/real_data_rbf_rom_model.pkl"):
    """使用训练好的真实数据模型进行预测"""
    try:
        import joblib
        # 加载模型
        model_data = joblib.load(model_path)
        # 兼容旧模型
        mean_field = model_data.get('mean_field', 0)
        # 创建模型实例
        rom = RealDataReducedOrderModel(
            model_data['pod_modes'],
            model_data['rbf_interpolators'],
            model_data['param_mins'],
            model_data['param_maxs'],
            mean_field
        )
        # 预测
        pred_field = rom.predict(params_dict)
        return pred_field
    except Exception as e:
        print(f"预测失败: {e}")
        return None

# ===========================================
# 8. 降阶模型预测器
# ===========================================
class ReducedOrderModel:
    def __init__(self, pod_modes, rbf_interpolators, param_mins, param_maxs, mean_field=None):
        self.pod_modes = pod_modes
        self.rbf_interpolators = rbf_interpolators
        self.param_mins = param_mins
        self.param_maxs = param_maxs
        self.n_modes = len(rbf_interpolators)
        # mean_field: shape (自由度, 1)
        if mean_field is None:
            self.mean_field = 0  # 兼容旧模型
        else:
            self.mean_field = mean_field
    def predict(self, params, t, shape=(40, 40)):
        input_vector = [params['viscosity'], params['velocity'], params['temperature'], t]
        normalized_input = (np.array(input_vector) - self.param_mins) / (self.param_maxs - self.param_mins)
        pred_coeffs = np.array([
            interp(
                normalized_input[0], 
                normalized_input[1], 
                normalized_input[2], 
                normalized_input[3]
            )
            for interp in self.rbf_interpolators
        ])
        reconstructed_vector = self.pod_modes @ pred_coeffs
        # 加回均场
        if isinstance(self.mean_field, np.ndarray):
            reconstructed_vector = reconstructed_vector + self.mean_field.flatten()
        reconstructed_field = reconstructed_vector.reshape(shape)
        return reconstructed_field

# 修改主程序以支持真实数据训练
if __name__ == "__main__":
    print("=== 选择训练模式 ===")
    print("1. 使用模拟数据训练 (原有功能)")
    print("2. 使用真实数据训练 (新功能)")
    choice = input("请选择训练模式 (1 或 2): ").strip()
    if choice == "1":
        print("\n=== 使用模拟数据训练 ===")
        main()
    elif choice == "2":
        print("\n=== 使用真实数据训练 ===")
        train_with_real_data()
    else:
        print("无效选择，程序退出")