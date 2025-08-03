import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import argparse
from scipy.interpolate import griddata
from datetime import datetime

# --------- 字体设置 ---------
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
MODEL_PATH = os.path.join(RESULT_DIR, 'dmd_model.npz')

# --------- 辅助函数 ---------
def load_dmd_model(model_path):
    """
    加载DMD模型参数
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

def compute_vorticity(u, v, nx, ny):
    """
    根据速度场计算涡量
    """
    u_grid = np.real(u).reshape(ny, nx)
    v_grid = np.real(v).reshape(ny, nx)
    dx = 1.0
    dy = 1.0
    dudy, dudx = np.gradient(u_grid, dy, dx)
    dvdy, dvdx = np.gradient(v_grid, dy, dx)
    return (dvdx - dudy).flatten()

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
    可视化单个时间点的预测结果（采用demo.py的方法）
    """
    # 创建网格
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    # 计算涡量
    vort = compute_vorticity(predicted_state[:nx*ny], predicted_state[nx*ny:], nx, ny)
    vort_grid = vort.reshape(ny, nx)
    
    # 使用demo.py的可视化方法
    fig, axes = plt.subplots(2, 2, figsize=(20, 16), constrained_layout=True)
    
    # 预测涡量场
    ax = axes[0, 0]
    c0 = ax.contourf(X_grid, Y_grid, vort_grid, levels=50, cmap='viridis')
    ax.set_title(f'DMD预测涡量场 t={target_time:.1f}s')
    fig.colorbar(c0, ax=ax, label='涡量')
    
    # 预测速度场u分量
    ax = axes[0, 1]
    u_grid = np.real(predicted_state[:nx*ny]).reshape(ny, nx)
    c1 = ax.contourf(X_grid, Y_grid, u_grid, levels=50, cmap='RdBu_r')
    ax.set_title(f'预测速度场u分量 t={target_time:.1f}s')
    fig.colorbar(c1, ax=ax, label='u速度')
    
    # 预测速度场v分量
    ax = axes[1, 0]
    v_grid = np.real(predicted_state[nx*ny:]).reshape(ny, nx)
    c2 = ax.contourf(X_grid, Y_grid, v_grid, levels=50, cmap='RdBu_r')
    ax.set_title(f'预测速度场v分量 t={target_time:.1f}s')
    fig.colorbar(c2, ax=ax, label='v速度')
    
    # 速度场模
    ax = axes[1, 1]
    velocity_magnitude = np.sqrt(u_grid**2 + v_grid**2)
    c3 = ax.contourf(X_grid, Y_grid, velocity_magnitude, levels=50, cmap='viridis')
    ax.set_title(f'预测速度场模 t={target_time:.1f}s')
    fig.colorbar(c3, ax=ax, label='速度模')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"结果已保存为: {save_path}")
    
    plt.show()
    plt.close(fig)

def visualize_time_series(predicted_states, time_series, nx=80, ny=60, save_path=None):
    """
    可视化时间序列预测结果（采用demo.py的方法）
    """
    # 创建网格
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    # 选择几个关键时间点进行可视化
    num_plots = min(8, len(time_series))
    plot_indices = np.linspace(0, len(time_series)-1, num_plots, dtype=int)
    
    # 使用更大的画布，2行4列布局
    fig, axes = plt.subplots(2, 4, figsize=(24, 12), constrained_layout=True)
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
    
    # 如果子图数量不足，隐藏多余的子图
    for i in range(num_plots, len(axes)):
        axes[i].set_visible(False)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"结果已保存为: {save_path}")
    
    plt.show()
    plt.close(fig)

def create_animation(predicted_states, time_series, nx=80, ny=60, save_path=None):
    """
    创建时间序列动画（采用demo.py的方法）
    """
    from matplotlib.animation import FuncAnimation
    
    # 创建网格
    x = np.linspace(0, 100, nx)
    y = np.linspace(0, 60, ny)
    X_grid, Y_grid = np.meshgrid(x, y)
    
    # 计算全局色阶范围（采用demo.py的方法）
    print("计算全局色阶范围...")
    all_vort_values = []
    for frame in range(len(time_series)):
        vort = compute_vorticity(predicted_states[:nx*ny, frame], predicted_states[nx*ny:, frame], nx, ny)
        all_vort_values.append(vort.reshape(ny, nx))
    
    all_vort_array = np.array(all_vort_values)
    vmin_global = np.min(all_vort_array)
    vmax_global = np.max(all_vort_array)
    print(f"全局色阶范围: [{vmin_global:.4f}, {vmax_global:.4f}]")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # 初始化色条（只绘制一次）
    im = ax.contourf(X_grid, Y_grid, all_vort_values[0], levels=50, cmap='viridis', 
                     vmin=vmin_global, vmax=vmax_global)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('涡量')
    
    def update(frame):
        ax.clear()
        
        # 计算涡量
        vort = compute_vorticity(predicted_states[:nx*ny, frame], predicted_states[nx*ny:, frame], nx, ny)
        vort_grid = vort.reshape(ny, nx)
        
        # 使用全局色阶范围绘制
        im = ax.contourf(X_grid, Y_grid, vort_grid, levels=50, cmap='viridis',
                        vmin=vmin_global, vmax=vmax_global)
        ax.set_title(f'DMD预测涡量场 t={time_series[frame]:.1f}s')
        
        return im,
    
    ani = FuncAnimation(fig, update, frames=len(time_series), interval=200)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer='pillow', fps=5)
        print(f"动画已保存为: {save_path}")
    
    plt.show()
    plt.close(fig)

def get_model_name(model_path):
    """
    从模型文件路径提取模型名称
    """
    # 从路径中提取模型名称，如果没有特殊标识，使用默认名称
    model_dir = os.path.dirname(model_path)
    model_file = os.path.basename(model_path)
    
    # 如果模型文件在特定目录，可以提取模型名称
    if "dmd_model" in model_file:
        return "DMD模型"
    else:
        return "DMD模型"  # 默认名称

def get_time_range_folder_name(mode, time, start_time, end_time):
    """
    根据预测模式和时间参数生成时间范围文件夹名称
    """
    if mode == 1:
        # 单时间点预测：使用时间点作为文件夹名
        return f"t{time:.1f}s"
    else:
        # 时间序列预测：使用时间范围作为文件夹名
        return f"{start_time:.1f}s-{end_time:.1f}s"

def find_existing_time_folder(model_dir, time_folder_name):
    """
    查找是否存在相同时间范围的文件夹
    """
    if not os.path.exists(model_dir):
        return None
    
    # 检查是否存在相同名称的文件夹
    existing_folder = os.path.join(model_dir, time_folder_name)
    if os.path.exists(existing_folder):
        return existing_folder
    
    return None

# --------- 主函数 ---------
def main():
    parser = argparse.ArgumentParser(description='DMD模型预测工具')
    parser.add_argument('--mode', type=int, choices=[1, 2], default=1,
                       help='模式选择: 1=单时间点预测, 2=时间序列预测')
    parser.add_argument('--model', type=str, default=MODEL_PATH,
                       help='模型文件路径')
    parser.add_argument('--time', type=float, default=10.0,
                       help='目标时间点 (模式1)')
    parser.add_argument('--start-time', type=float, default=0.0,
                       help='开始时间 (模式2)')
    parser.add_argument('--end-time', type=float, default=20.0,
                       help='结束时间 (模式2)')
    parser.add_argument('--num-steps', type=int, default=50,
                       help='时间步数 (模式2)')
    parser.add_argument('--nx', type=int, default=80,
                       help='x方向网格数')
    parser.add_argument('--ny', type=int, default=60,
                       help='y方向网格数')
    parser.add_argument('--save', action='store_true',
                       help='是否保存结果')
    parser.add_argument('--animation', action='store_true',
                       help='是否生成动画 (模式2)')
    
    args = parser.parse_args()
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"[ERROR] 模型文件不存在: {args.model}")
        print("请先运行 demo.py 训练模型")
        return
    
    # 加载模型
    Phi, eigenvalues, b, r, dt = load_dmd_model(args.model)
    if Phi is None:
        return
    
    # 创建文件组织结构
    model_name = get_model_name(args.model)
    time_folder_name = get_time_range_folder_name(args.mode, args.time, args.start_time, args.end_time)
    
    # 创建模型文件夹
    model_dir = os.path.join(RESULT_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # 查找或创建时间范围文件夹
    experiment_dir = find_existing_time_folder(model_dir, time_folder_name)
    if experiment_dir is None:
        # 创建新的时间范围文件夹
        experiment_dir = os.path.join(model_dir, time_folder_name)
        os.makedirs(experiment_dir, exist_ok=True)
        print(f"创建新的预测文件夹: {experiment_dir}")
    else:
        print(f"使用现有预测文件夹: {experiment_dir}")
    
    # 保存预测参数信息
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    params_file = os.path.join(experiment_dir, f"prediction_params_{timestamp}.txt")
    with open(params_file, 'w', encoding='utf-8') as f:
        f.write(f"DMD预测参数信息\n")
        f.write(f"================\n")
        f.write(f"模型名称: {model_name}\n")
        f.write(f"预测模式: {args.mode}\n")
        f.write(f"模型文件: {args.model}\n")
        f.write(f"网格尺寸: {args.nx} x {args.ny}\n")
        f.write(f"模态数: {r}\n")
        f.write(f"时间步长: {dt}\n")
        if args.mode == 1:
            f.write(f"目标时间: {args.time:.1f}s\n")
        else:
            f.write(f"时间范围: {args.start_time:.1f}s 到 {args.end_time:.1f}s\n")
            f.write(f"时间步数: {args.num_steps}\n")
        f.write(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"是否保存结果: {args.save}\n")
        f.write(f"是否生成动画: {args.animation}\n")
    
    if args.mode == 1:
        # 模式一：单时间点预测
        predicted_state = predict_single_time(Phi, eigenvalues, b, args.time, dt, args.nx, args.ny)
        
        # 总是保存图片
        save_path = os.path.join(experiment_dir, f'single_prediction_t{args.time:.1f}s_{timestamp}.png')
        
        visualize_single_prediction(predicted_state, args.nx, args.ny, args.time, save_path)
        
    elif args.mode == 2:
        # 模式二：时间序列预测
        predicted_states, time_series = predict_time_series(
            Phi, eigenvalues, b, args.start_time, args.end_time, args.num_steps, dt, args.nx, args.ny
        )
        
        # 总是保存时间序列图片
        save_path = os.path.join(experiment_dir, f'time_series_prediction_{args.start_time:.1f}s_to_{args.end_time:.1f}s_{timestamp}.png')
        
        visualize_time_series(predicted_states, time_series, args.nx, args.ny, save_path)
        
        # 根据参数决定是否生成动画
        if args.animation:
            anim_path = os.path.join(experiment_dir, f'time_series_animation_{args.start_time:.1f}s_to_{args.end_time:.1f}s_{timestamp}.gif')
            create_animation(predicted_states, time_series, args.nx, args.ny, anim_path)

if __name__ == '__main__':
    main() 