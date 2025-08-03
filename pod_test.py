# 2×2网格
# 3个训练工况
# 2个传感器位置（节点1和4）
# 1个测试工况

import numpy as np
from scipy.linalg import svd
import matplotlib.pyplot as plt
import csv
import warnings
import os

# 忽略matplotlib的字体警告
warnings.filterwarnings("ignore", category=UserWarning)

# 设置matplotlib参数
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
plt.rcParams['mathtext.fontset'] = 'cm'  # 设置数学字体

def load_magnetic_data(csv_file):
    """从CSV文件读取磁场数据"""
    data = []
    with open(csv_file, 'r') as f:
        csv_reader = csv.reader(f)
        for row in csv_reader:
            # 从第4列到最后一列
            magnetic_values = [float(x) for x in row[3:]]
            data.append(magnetic_values)
    return np.array(data)

def normalize_data(data):
    """数据归一化"""
    # 使用最大值归一化而不是标准化
    max_val = np.max(np.abs(data))
    return data / max_val, max_val

def denormalize_data(normalized_data, max_val):
    """数据反归一化"""
    return normalized_data * max_val

def create_pod_model(data, n_modes=2, sensor_positions=None):
    """
    创建POD模型
    
    参数:
    data: 训练数据矩阵，形状为 (空间点数, 时间步数)
    n_modes: 保留的模态数量
    sensor_positions: 传感器位置列表，例如 [0,3] 表示选择第1个和第4个点
    
    返回:
    pod_basis: POD基函数
    sensor_pos: 传感器位置
    reduced_basis: 降维基矩阵
    """
    # 执行SVD分解
    U, s, VT = svd(data, full_matrices=False)
    
    # 选择前n_modes个模态
    pod_basis = U[:, :n_modes]
    
    # 如果没有指定传感器位置，默认使用第一个和最后一个点
    if sensor_positions is None:
        sensor_pos = [0, -1]
    else:
        sensor_pos = sensor_positions
        
    # 检查传感器位置的有效性
    n_points = data.shape[0]
    for pos in sensor_pos:
        if pos < 0:
            pos = n_points + pos  # 处理负数索引
        if pos >= n_points:
            raise ValueError(f"传感器位置 {pos} 超出范围，总点数为 {n_points}")
    
    # 创建降维基矩阵
    reduced_basis = pod_basis[sensor_pos, :]
    
    return pod_basis, sensor_pos, reduced_basis

def predict_full_field(sensor_values, pod_basis, reduced_basis, sensor_pos, max_val):
    """
    使用传感器数据预测完整场
    
    参数:
    sensor_values: 传感器测量值
    pod_basis: POD基函数
    reduced_basis: 降维基矩阵
    sensor_pos: 传感器位置
    max_val: 归一化因子
    """
    # 归一化传感器数据
    sensor_values_norm = sensor_values / max_val
    
    # 求解投影系数
    alpha = np.linalg.lstsq(reduced_basis, sensor_values_norm, rcond=None)[0]
    
    # 重构归一化场
    reconstructed_norm = pod_basis @ alpha
    
    # 反归一化
    return reconstructed_norm * max_val

def demonstrate_pod_prediction(normalized_train_data, valid_data, max_val, r):
    """POD模型使用示例"""
    print("\n===== POD模型使用示例 =====")
    
    # 展示不同传感器位置的效果
    sensor_positions_list = [
        [2, 7],     # 第3个和第8个点
        [3, 8],     # 第4个和第9个点
        [1, 6],     # 第2个和第7个点
        [0, -1]      # 第1个和最后一个点
    ]
    
    best_error = float('inf')
    best_positions = None
    
    for sensor_positions in sensor_positions_list:
        print(f"\n使用传感器位置: 点{sensor_positions[0]+1}和点{sensor_positions[1]+1}")
        
        # 1. 创建模型
        pod_basis, sensor_pos, reduced_basis = create_pod_model(normalized_train_data, 
                                                              n_modes=r, 
                                                              sensor_positions=sensor_positions)
        
        total_error = 0
        n_tests = 0
        
        # 2. 使用验证数据进行测试
        test_indices = [0, 5, 10]  # 测试几个不同时刻
        
        for idx in test_indices:
            print(f"\n测试时刻 {idx}:")
            true_field = valid_data[:, idx]
            sensor_data = true_field[sensor_pos]
            
            # 预测完整场
            predicted_field = predict_full_field(sensor_data, pod_basis, reduced_basis, 
                                              sensor_pos, max_val)
            
            # 计算误差
            rel_error = np.mean(np.abs((predicted_field - true_field)/true_field * 100))
            max_error = np.max(np.abs((predicted_field - true_field)/true_field * 100))
            
            total_error += rel_error
            n_tests += 1
            
            print(f"- 平均相对误差: {rel_error:.4f}%")
            print(f"- 最大相对误差: {max_error:.4f}%")
            
            # 显示每个点的具体值
            if idx == 0:  # 只显示第一个时刻的详细结果
                print("\n各点的值对比:")
                for i, (true, pred) in enumerate(zip(true_field, predicted_field)):
                    error = abs((pred - true)/true * 100)
                    if i in sensor_pos:
                        point_type = "（传感器点）"
                    else:
                        point_type = "（预测点）"
                    print(f"点{i+1}{point_type}: 真实值={true:.2f}, 预测值={pred:.2f}, 相对误差={error:.2f}%")
        
        # 计算平均误差
        avg_error = total_error / n_tests
        if avg_error < best_error:
            best_error = avg_error
            best_positions = sensor_positions
    
    print(f"\n最佳传感器位置: 点{best_positions[0]+1}和点{best_positions[1]+1}")
    print(f"最佳平均相对误差: {best_error:.4f}%")

def test_pod_reconstruction(train_data, normalized_train_data, max_val, r, POD_basis):
    """测试POD重构对训练数据的效果"""
    print("\n===== POD重构测试（训练数据） =====")
    
    # 选择几个时刻进行测试
    test_times = [0, 100, 1000]  # 减少测试时刻数量
    
    for time_idx in test_times:
        print(f"\n时刻 {time_idx} 的重构效果:")
        # 获取真实数据
        true_field = train_data[:, time_idx]
        
        # 获取归一化数据
        normalized_field = normalized_train_data[:, time_idx]
        
        # 计算投影系数
        alpha = POD_basis.T @ normalized_field
        
        # 重构场
        reconstructed_norm = POD_basis @ alpha
        reconstructed_field = reconstructed_norm * max_val
        
        # 计算误差
        rel_error = np.mean(np.abs((reconstructed_field - true_field)/true_field * 100))
        max_error = np.max(np.abs((reconstructed_field - true_field)/true_field * 100))
        
        print(f"平均相对误差: {rel_error:.4f}%")
        print(f"最大相对误差: {max_error:.4f}%")
        
        # 显示详细数据
        print("\n各点的值对比:")
        print("点号\t真实值\t\t重构值\t\t相对误差")
        print("-" * 50)
        for i, (true, pred) in enumerate(zip(true_field, reconstructed_field)):
            error = abs((pred - true)/true * 100)
            print(f"{i+1}\t{true:.2f}\t\t{pred:.2f}\t\t{error:.2f}%")
        
        # 可视化比较
        plt.figure(figsize=(10, 6))
        points = range(1, len(true_field) + 1)
        plt.plot(points, true_field, 'bo-', label='原始数据', linewidth=2)
        plt.plot(points, reconstructed_field, 'r--', label='重构数据', linewidth=2)
        plt.xlabel('空间点编号')
        plt.ylabel('磁场值')
        plt.title(f'时刻{time_idx}的POD重构效果对比')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join("heat_sample/POD_WENTAI/pic", f'时刻{time_idx}重构效果.png'), dpi=300)
        plt.close()

def get_dataset_name(filepath):
    """从文件路径中提取数据集名称"""
    import os
    # 获取文件名（不含路径）
    filename = os.path.basename(filepath)
    # 移除.csv后缀
    dataset_name = filename.replace('.csv', '')
    return dataset_name

def plot_singular_values_analysis(s, dataset_name):
    """详细分析和绘制奇异值及其权重分布"""
    # 确保输出目录存在
    pic_dir = "heat_sample/POD_WENTAI/pic"
    os.makedirs(pic_dir, exist_ok=True)
    
    # 计算能量比例
    energy_ratio = s**2 / np.sum(s**2)
    cumulative_energy = np.cumsum(energy_ratio)
    
    # 创建一个包含两个子图的图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
    
    # 1. 奇异值衰减图（对数尺度）
    ax1.semilogy(range(1, len(s) + 1), s, 'bo-', linewidth=2, markersize=8)
    ax1.grid(True)
    ax1.set_xlabel('模态序号', fontsize=12)
    ax1.set_ylabel('奇异值', fontsize=12)
    ax1.set_title('奇异值衰减曲线（对数尺度）', fontsize=14)
    
    # 添加前5个奇异值的具体数值标注
    for i in range(min(5, len(s))):
        ax1.annotate(f'{s[i]:.2e}', 
                    xy=(i+1, s[i]), 
                    xytext=(10, 10),
                    textcoords='offset points',
                    ha='left',
                    va='bottom')
    
    # 2. 能量占比和累积能量图
    ax2.bar(range(1, len(energy_ratio) + 1), energy_ratio * 100, 
            alpha=0.6, color='skyblue', label='单个模态能量占比')
    ax2.plot(range(1, len(cumulative_energy) + 1), cumulative_energy * 100, 
            'r.-', linewidth=2, label='累积能量占比')
    
    # 添加重要能量阈值的水平线
    thresholds = [0.9, 0.95, 0.99, 0.999]
    colors = ['g', 'y', 'orange', 'r']
    for threshold, color in zip(thresholds, colors):
        ax2.axhline(y=threshold*100, color=color, linestyle='--', 
                    label=f'{threshold*100}%能量')
    
    ax2.grid(True)
    ax2.set_xlabel('模态序号', fontsize=12)
    ax2.set_ylabel('能量占比 (%)', fontsize=12)
    ax2.set_title('模态能量分布', fontsize=14)
    ax2.legend(loc='right')
    
    # 在图中添加关键信息文本框
    info_text = (f"总模态数: {len(s)}\n"
                f"90%能量需要的模态数: {np.where(cumulative_energy >= 0.9)[0][0] + 1}\n"
                f"95%能量需要的模态数: {np.where(cumulative_energy >= 0.95)[0][0] + 1}\n"
                f"99%能量需要的模态数: {np.where(cumulative_energy >= 0.99)[0][0] + 1}\n"
                f"99.9%能量需要的模态数: {np.where(cumulative_energy >= 0.999)[0][0] + 1}")
    
    # 在第二个子图中添加文本框
    ax2.text(0.95, 0.5, info_text,
             transform=ax2.transAxes,
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'),
             verticalalignment='center',
             horizontalalignment='right',
             fontsize=10)
    
    # 调整子图之间的间距
    plt.tight_layout()
    
    # 修改保存路径，加入数据集标识
    plt.savefig(os.path.join(pic_dir, f'{dataset_name}_奇异值分析.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 打印关键信息
    print("\n===== 奇异值分析 =====")
    print(f"前10个奇异值:")
    for i in range(min(10, len(s))):
        print(f"λ_{i+1} = {s[i]:.4e} (能量占比: {energy_ratio[i]*100:.4f}%)")
    
    print("\n累积能量分布:")
    for threshold in [0.9, 0.95, 0.99, 0.999, 0.9999]:
        modes = np.where(cumulative_energy >= threshold)[0][0] + 1
        print(f"达到{threshold*100}%能量需要{modes}个模态")

def test_validation_data(valid_data, normalized_train_data, max_val, r, POD_basis, train_name, valid_name):
    """测试POD模型在验证数据上的表现"""
    pic_dir = "heat_sample/POD_WENTAI/pic"
    os.makedirs(pic_dir, exist_ok=True)
    
    # 选择几个时刻进行测试
    test_times = [0, 5, 10]  # 测试不同时刻
    
    # 传感器位置组合
    sensor_positions_list = [
        [0, -1],    # 第1个和最后一个点
        [2, 7],     # 第3个和第8个点
        [3, 8],     # 第4个和第9个点
        [1, 6],     # 第2个和第7个点
    ]
    
    best_error = float('inf')
    best_positions = None
    best_time = None
    
    for time_idx in test_times:
        print(f"\n时刻 {time_idx} 的验证效果:")
        true_field = valid_data[:, time_idx]
        
        for sensor_pos in sensor_positions_list:
            print(f"\n使用传感器位置: 点{sensor_pos[0]+1}和点{sensor_pos[1]+1 if sensor_pos[1] != -1 else len(true_field)}")
            
            # 获取传感器数据
            sensor_data = true_field[sensor_pos]
            
            # 归一化传感器数据
            sensor_data_norm = sensor_data / max_val
            
            # 创建降维基矩阵
            reduced_basis = POD_basis[sensor_pos, :]

# 求解投影系数
            alpha = np.linalg.lstsq(reduced_basis, sensor_data_norm, rcond=None)[0]
            
            # 重构场
            reconstructed_norm = POD_basis @ alpha
            reconstructed_field = reconstructed_norm * max_val
            
            # 计算误差
            rel_error = np.mean(np.abs((reconstructed_field - true_field)/true_field * 100))
            max_error = np.max(np.abs((reconstructed_field - true_field)/true_field * 100))
            
            print(f"平均相对误差: {rel_error:.4f}%")
            print(f"最大相对误差: {max_error:.4f}%")
            
            if rel_error < best_error:
                best_error = rel_error
                best_positions = sensor_pos
                best_time = time_idx
            
            # 显示详细数据
            print("\n各点的值对比:")
            print("点号\t真实值\t\t重构值\t\t相对误差\t状态")
            print("-" * 70)
            for i, (true, pred) in enumerate(zip(true_field, reconstructed_field)):
                error = abs((pred - true)/true * 100)
                status = "传感器点" if i in sensor_pos else "预测点"
                print(f"{i+1}\t{true:.2f}\t\t{pred:.2f}\t\t{error:.2f}%\t\t{status}")
            
            # 可视化比较
            plt.figure(figsize=(12, 6))
            points = range(1, len(true_field) + 1)
            plt.plot(points, true_field, 'bo-', label='真实数据', linewidth=2)
            plt.plot(points, reconstructed_field, 'r--', label='重构数据', linewidth=2)
            
            # 标记传感器点
            sensor_points = [p+1 if p != -1 else len(true_field) for p in sensor_pos]
            sensor_values = [true_field[p] for p in sensor_pos]
            plt.plot(sensor_points, sensor_values, 'gs', markersize=10, label='传感器位置')
            
            plt.xlabel('空间点编号')
            plt.ylabel('磁场值')
            plt.title(f'验证数据时刻{time_idx}的重构效果 (传感器点: {sensor_points})')
            plt.legend()
            plt.grid(True)
            
            # 修改图片保存路径，加入训练集和验证集标识
            plt.savefig(os.path.join(pic_dir, 
                        f'{train_name}_训练_{valid_name}_验证_时刻{time_idx}_传感器{sensor_points}_重构效果.png'), 
                        dpi=300)
            plt.close()
    
    print(f"\n最佳重构效果:")
    print(f"时刻: {best_time}")
    print(f"传感器位置: 点{best_positions[0]+1}和点{best_positions[1]+1 if best_positions[1] != -1 else len(true_field)}")
    print(f"平均相对误差: {best_error:.4f}%")

def analyze_pod_issues(train_data, valid_data, POD_basis, normalized_train_data, train_name, valid_name):
    """分析POD模型性能问题"""
    pic_dir = "heat_sample/POD_WENTAI/pic"
    os.makedirs(pic_dir, exist_ok=True)
    
    # 1. 分析数据分布
    print("\n1. 数据分布分析:")
    print("训练集统计信息:")
    print(f"均值: {np.mean(train_data):.4f}")
    print(f"标准差: {np.std(train_data):.4f}")
    print(f"最大值: {np.max(train_data):.4f}")
    print(f"最小值: {np.min(train_data):.4f}")
    
    print("\n验证集统计信息:")
    print(f"均值: {np.mean(valid_data):.4f}")
    print(f"标准差: {np.std(valid_data):.4f}")
    print(f"最大值: {np.max(valid_data):.4f}")
    print(f"最小值: {np.min(valid_data):.4f}")
    
    # 2. 分析POD基函数特征
    print("\n2. POD基函数分析:")
    basis_importance = np.abs(POD_basis).sum(axis=1)  # 每个空间点在所有基函数中的重要性
    most_important_points = np.argsort(basis_importance)[::-1][:5]
    print("\n最重要的5个空间点（基于POD基函数）:")
    for idx in most_important_points:
        print(f"点{idx+1}: 重要性得分 = {basis_importance[idx]:.4f}")
    
    # 3. 分析不同能量阈值的影响
    print("\n3. 能量阈值分析:")
    U, s, VT = svd(normalized_train_data, full_matrices=False)
    energy_ratio = s**2 / np.sum(s**2)
cumulative_energy = np.cumsum(energy_ratio)

    thresholds = [0.9, 0.95, 0.99, 0.999, 0.9999]
    for threshold in thresholds:
        r = np.where(cumulative_energy >= threshold)[0][0] + 1
        print(f"能量阈值 {threshold*100}%: 需要 {r} 个模态")
    
    # 4. 可视化POD基函数
    plt.figure(figsize=(12, 6))
    for i in range(min(3, POD_basis.shape[1])):  # 显示前3个基函数
        plt.plot(range(1, POD_basis.shape[0] + 1), POD_basis[:, i], 
                label=f'基函数 {i+1}', linewidth=2)
    plt.xlabel('空间点编号')
    plt.ylabel('基函数值')
    plt.title('前3个POD基函数的空间分布')
    plt.legend()
    plt.grid(True)
    
    # 修改图片保存路径，加入数据集标识
    plt.savefig(os.path.join(pic_dir, f'{train_name}_POD基函数分析.png'), dpi=300)
    plt.close()
    
    # 5. 建议最优传感器位置
    print("\n4. 建议的传感器位置:")
    # 基于基函数幅值变化选择传感器位置
    basis_variation = np.std(POD_basis, axis=1)
    best_sensor_positions = np.argsort(basis_variation)[::-1][:5]
    print("基于基函数变化推荐的传感器位置（前5个）:")
    for pos in best_sensor_positions:
        print(f"点{pos+1}: 变化程度 = {basis_variation[pos]:.4f}")

def main():
    """主程序"""
    # 确保输出目录存在
    pic_dir = "heat_sample/POD_WENTAI/pic"
    os.makedirs(pic_dir, exist_ok=True)
    
    # 读取数据
    train_csv = "heat_sample/POD_WENTAI/稳态温度.csv"
    train_name = get_dataset_name(train_csv)
    magnetic_data = load_magnetic_data(train_csv)

    # 读取验证参数
    valid_csv = "heat_sample/POD_WENTAI/稳态温度验证.csv"
    valid_name = get_dataset_name(valid_csv)
    valid_data = load_magnetic_data(valid_csv)

    # 转置数据使其符合POD分析要求（每列是一个快照）
    train_data = magnetic_data.T
    valid_data = valid_data.T

    # 数据归一化
    normalized_train_data, max_val = normalize_data(train_data)

    print("磁场数据形状:", train_data.shape)
    print("快照矩阵u(前5行，前3列):\n", train_data[:5, :3])

    # =====2.pod基函数构建=====
    # 奇异值分解
    U, s, VT = svd(normalized_train_data, full_matrices=False) 

    # 计算能量占比
    energy_ratio = s**2 / np.sum(s**2)
    cumulative_energy = np.cumsum(energy_ratio)

    # 根据能量占比选择模态数
    energy_threshold = 0.9999  # 99.99%的能量
    r = max(2, np.where(cumulative_energy >= energy_threshold)[0][0] + 1)  # 至少保留2个模态
    print(f"\n选择模态数: {r} (累积能量占比: {cumulative_energy[r-1]*100:.4f}%)")

    # POD基（前r列）
    POD_basis = U[:, :r]

    print("\n奇异值 (前10个):\n", s[:10])
    print("POD基函数(前5行，所选模态数):\n", POD_basis[:5, :])

    # 绘制能量分布
    plt.figure(figsize=(12, 8))

    # 能量占比柱状图（只显示前10个模态）
plt.subplot(2, 1, 1)
    n_modes_show = 10  # 显示前10个模态
    bars = plt.bar(range(1, n_modes_show + 1), energy_ratio[:n_modes_show] * 100, color='skyblue')
    plt.plot(range(1, n_modes_show + 1), energy_ratio[:n_modes_show] * 100, 'ro-')
plt.xlabel('模态阶数', fontsize=12)
plt.ylabel('能量占比 (%)', fontsize=12)
    plt.title('各阶模态能量占比分布（前10阶）', fontsize=14)
plt.grid(axis='y', linestyle='--')
    plt.yscale('log')  # 使用对数坐标以更好地显示数值差异

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2e}%', ha='center', va='bottom')

# 累积能量占比曲线
plt.subplot(2, 1, 2)
    plt.plot(range(1, n_modes_show + 1), cumulative_energy[:n_modes_show] * 100, 'bo-')
    plt.axhline(y=99.9999, color='r', linestyle='--', label='99.9999%阈值')
plt.xlabel('模态阶数', fontsize=12)
    plt.ylabel('累积能量占比 (%)', fontsize=12)
    plt.title('累积能量占比曲线（前10阶）', fontsize=14)
plt.legend()
plt.grid(True)

plt.tight_layout()
    plt.savefig(os.path.join(pic_dir, f'{train_name}_模态能量占比分析.png'), dpi=300)
    plt.close()

    # 在执行SVD分解后添加奇异值分析
    plot_singular_values_analysis(s, train_name)

    # 调用示例函数进行预测
    demonstrate_pod_prediction(normalized_train_data, valid_data, max_val, r)

    # 测试POD重构效果
    test_pod_reconstruction(train_data, normalized_train_data, max_val, r, POD_basis)
    
    # 测试验证数据
    test_validation_data(valid_data, normalized_train_data, max_val, r, POD_basis, train_name, valid_name)

    # 分析POD问题
    analyze_pod_issues(train_data, valid_data, POD_basis, normalized_train_data, train_name, valid_name)

if __name__ == "__main__":
    main()



