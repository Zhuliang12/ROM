# 一维热传导方程 左端温度为100℃，右端温度恒定为0℃。随着时间推移，杆上的温度会从左到右逐渐升高
# 问题：无法测量整根杆的温度，布置了5个传感器，通过5个传感器的数据，预测杆上的任意一点的温度

# 生成训练数据：使用高保真模型（热扩散模拟器）生成包含参数变化的数据（这里我们变化初始条件、边界条件和热源位置）。
# 输入为传感器数据（时间序列），输出为整个物理场（空间分布）。考虑到输入是时间序列，输出是空间分布，我们可以使用一个“编码器-解码器”结构，
# 其中编码器处理传感器时间序列，解码器生成空间场
# 训练模型：使用生成的数据训练模型。
# 评估：展示模型如何从传感器数据重建全场，特别是在一些未见过的测试工况上

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import TensorDataset, DataLoader
import os

# 设置matplotlib支持中文
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
matplotlib.rcParams['axes.unicode_minus'] = False   # 正常显示负号

# 固定随机种子以确保可重复性
torch.manual_seed(42)
np.random.seed(42)

def ensure_pic_dir():
    pic_dir = os.path.join(os.path.dirname(__file__), 'pic')
    if not os.path.exists(pic_dir):
        os.makedirs(pic_dir)
    return pic_dir

# ======================
# 1. 热扩散模拟（高保真模型）
# ======================

class HeatDiffusionSimulator:
    """高级热扩散模拟器，包含参数变化和物理场可视化"""
    def __init__(self, length=1.0, nodes=101, dt=0.01):
        """
        初始化热扩散模拟器
        支持随时间变化的物理参数
        """
        self.length = length
        self.nodes = nodes
        self.dx = length / (nodes - 1)
        self.dt = dt
        self.x_positions = np.linspace(0, self.length, nodes)
        
        # 随时间变化的参数
        self.alpha_base = 0.1  # 基础热扩散系数
        self.alpha_variation = 0.2  # 变化范围
        self.variation_rate = 0.001  # 变化速率
        
        # 初始化温度场
        self.temperature = np.zeros(nodes)
        self.current_alpha = self.alpha_base
        
    def set_initial_condition(self):
        """设置随机的初始温度分布"""
        # 随机热源位置和强度
        sources = np.random.randint(3, 6)  # 3-5个热源
        for _ in range(sources):
            position = np.random.uniform(0.1, 0.9)
            intensity = np.random.uniform(0.5, 1.5)
            width = np.random.uniform(0.05, 0.15)
            
            self.temperature += intensity * np.exp(
                -((self.x_positions - position) ** 2) / (2 * width ** 2))
            
        # 添加周期性变化
        periodic = 0.3 * np.sin(2 * np.pi * self.x_positions * 5)
        self.temperature += periodic
        
        # 添加随机噪声
        self.temperature += np.random.normal(0, 0.1, self.nodes)
        
        # 保证在合理范围内
        self.temperature = np.clip(self.temperature, 0, 3)

    def evolve_parameters(self):
        """随时间演变物理参数"""
        # 热扩散系数随时间变化
        variation = np.sin(2 * np.pi * self.variation_rate * np.random.random())
        self.current_alpha = self.alpha_base * (1 + self.alpha_variation * variation)
        
        # 随机边界条件变化
        self.left_temp = np.random.uniform(0.1, 0.5) if np.random.random() < 0.2 else None
        self.right_temp = np.random.uniform(0.1, 0.5) if np.random.random() < 0.2 else None
    
    def step(self):
        """执行一个时间步长的模拟"""
        new_temp = self.temperature.copy()
        
        # 使用显式有限差分法更新内部点
        for i in range(1, self.nodes-1):
            laplacian = (self.temperature[i-1] - 2*self.temperature[i] + self.temperature[i+1]) / self.dx**2
            new_temp[i] = self.temperature[i] + self.current_alpha * self.dt * laplacian
        
        # 应用边界条件
        if hasattr(self, 'left_temp') and self.left_temp is not None:
            new_temp[0] = self.left_temp
        if hasattr(self, 'right_temp') and self.right_temp is not None:
            new_temp[-1] = self.right_temp
            
        # 限制温度范围，防止数值爆炸
        new_temp = np.clip(new_temp, 0, 5)
        self.temperature = new_temp
        return self.temperature
    
    def simulate_with_sensors(self, sensor_positions, steps):
        """
        运行带传感器的模拟
        返回传感器数据和全场数据
        """
        sensor_indices = (np.array(sensor_positions) * (self.nodes - 1)).astype(int)
        sensor_data = np.zeros((steps, len(sensor_positions)))
        full_data = np.zeros((steps, self.nodes))
        alphas = np.zeros(steps)
        
        # 初始演变参数
        self.evolve_parameters()
        
        for i in range(steps):
            # 每10步改变一次参数
            if i % 10 == 0:
                self.evolve_parameters()
                
            full_data[i] = self.step()
            sensor_data[i] = full_data[i][sensor_indices]
            alphas[i] = self.current_alpha
            
        return sensor_data, full_data, alphas

# ======================
# 2. 生成训练数据（包含参数变化）
# ======================

def generate_training_data(num_samples=1000, sensor_positions=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], steps_per_sample=40):
    """生成包含参数变化的训练数据"""
    # 创建模拟器
    simulator = HeatDiffusionSimulator(nodes=101, dt=0.02)
    
    # 预分配数组
    all_sensor_data = np.zeros((num_samples, steps_per_sample, len(sensor_positions)))
    all_full_data = np.zeros((num_samples, steps_per_sample, simulator.nodes))
    all_alphas = np.zeros((num_samples, steps_per_sample))
    
    for i in range(num_samples):
        # 随机初始条件
        simulator.set_initial_condition()
        
        # 运行模拟
        sensor_data, full_data, alphas = simulator.simulate_with_sensors(sensor_positions, steps_per_sample)
        
        # 存储数据
        all_sensor_data[i] = sensor_data
        all_full_data[i] = full_data
        all_alphas[i] = alphas
        
        # 打印进度
        if (i + 1) % 100 == 0:
            print(f"已生成 {i+1}/{num_samples} 个样本")
    
    return all_sensor_data, all_full_data, all_alphas

# 生成数据
print("生成训练数据...")
sensor_data, full_data, alphas = generate_training_data(num_samples=1000)

# 全局min-max归一化到[0, 1]
sensor_min, sensor_max = sensor_data.min(), sensor_data.max()
full_min, full_max = full_data.min(), full_data.max()
sensor_data = (sensor_data - sensor_min) / (sensor_max - sensor_min)
full_data = (full_data - full_min) / (full_max - full_min)
print(f"[NORM] sensor_data归一化到[0, 1]，原min={sensor_min:.2e}, max={sensor_max:.2e}")
print(f"[NORM] full_data归一化到[0, 1]，原min={full_min:.2e}, max={full_max:.2e}")

# 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    sensor_data, full_data, test_size=0.2, random_state=42
)

# 转换为PyTorch张量
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 传感器位置
sensor_positions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
x_positions = np.linspace(0, 1, 101)

def print_stats_np(name, arr):
    print(f"[NP DEBUG] {name}: shape={arr.shape}, min={np.nanmin(arr):.4e}, max={np.nanmax(arr):.4e}, has_nan={np.isnan(arr).any()}, has_inf={np.isinf(arr).any()}")

print_stats_np('X_train (after split)', X_train)
print_stats_np('y_train (after split)', y_train)
print_stats_np('X_test (after split)', X_test)
print_stats_np('y_test (after split)', y_test)

def print_stats_tensor(name, tensor):
    print(f"[TENSOR DEBUG] {name}: shape={tensor.shape}, min={tensor.min().item():.4e}, max={tensor.max().item():.4e}, has_nan={torch.isnan(tensor).any().item()}, has_inf={torch.isinf(tensor).any().item()}")

print_stats_tensor('X_train', X_train)
print_stats_tensor('y_train', y_train)
print_stats_tensor('X_test', X_test)
print_stats_tensor('y_test', y_test)

# ======================
# 3. 端到端全局场预测模型
# ======================

class GlobalFieldPredictor(nn.Module):
    """全局物理场预测模型 - 使用传感器数据重建全场"""
    def __init__(self, num_sensors, num_output_nodes, time_steps, num_physical_params=1):
        super().__init__()
        self.num_sensors = num_sensors
        self.num_output_nodes = num_output_nodes
        self.time_steps = time_steps
        self.hidden_dim = 256
        self.latent_dim = 128
        self.num_physical_params = num_physical_params
        
        # 时空特征提取
        self.spatiotemporal_encoder = nn.Sequential(
            nn.Conv1d(num_sensors, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # 物理参数估计分支
        self.physical_param_estimator = nn.Sequential(
            nn.Linear(time_steps * num_sensors, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_physical_params)
        )
        
        # 位置编码
        self.position_embedding = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )
        
        # 物理信息融合
        self.fusion_layer = nn.Sequential(
            nn.Linear(256 + 64 + num_physical_params, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # 全场解码器
        self.field_decoder = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # 每个位置输出一个标量
        )
    
    def forward(self, x):
        # x形状: (batch, time_steps, num_sensors)
        batch_size = x.size(0)
        if not hasattr(self, '_debug_printed'):
            self._debug_printed = False
        debug = not self._debug_printed
        def print_stats(name, tensor):
            if debug:
                print(f"[DEBUG] {name}: shape={tensor.shape}, min={tensor.min().item():.4e}, max={tensor.max().item():.4e}, has_nan={torch.isnan(tensor).any().item()}, has_inf={torch.isinf(tensor).any().item()}")
        # 特征提取 (batch, time_steps, sensors) -> (batch, sensors, time_steps)
        spatial_features = x.permute(0, 2, 1)
        print_stats('spatial_features', spatial_features)
        out = spatial_features
        for i, layer in enumerate(self.spatiotemporal_encoder):
            out = layer(out)
            print_stats(f'spatiotemporal_encoder[{i}]', out)
        encoded = out.view(batch_size, -1)
        print_stats('encoded', encoded)
        # 物理参数估计
        physical_feature = x.reshape(batch_size, -1)
        print_stats('physical_feature', physical_feature)
        out_phys = physical_feature
        for i, layer in enumerate(self.physical_param_estimator):
            out_phys = layer(out_phys)
            print_stats(f'physical_param_estimator[{i}]', out_phys)
        physical_params = out_phys
        # 位置编码 (所有位置共享，用于生成位置相关特征)
        positions = torch.linspace(0, 1, self.num_output_nodes).view(1, -1, 1).repeat(batch_size, 1, 1)
        print_stats('positions', positions)
        out_pos = positions
        for i, layer in enumerate(self.position_embedding):
            out_pos = layer(out_pos)
            print_stats(f'position_embedding[{i}]', out_pos)
        position_emb = out_pos.view(batch_size, self.num_output_nodes, -1)
        print_stats('position_emb', position_emb)
        # 扩展特征用于融合
        encoded_exp = encoded.unsqueeze(1).repeat(1, self.num_output_nodes, 1)
        print_stats('encoded_exp', encoded_exp)
        physical_params_exp = physical_params.unsqueeze(1).repeat(1, self.num_output_nodes, 1)
        print_stats('physical_params_exp', physical_params_exp)
        # 融合: 全局特征 + 位置特征 + 物理参数
        fused = torch.cat([encoded_exp, position_emb, physical_params_exp], dim=-1)
        print_stats('fused', fused)
        # 解码全场
        out_fusion = fused
        for i, layer in enumerate(self.fusion_layer):
            out_fusion = layer(out_fusion)
            print_stats(f'fusion_layer[{i}]', out_fusion)
        out_decoder = out_fusion
        for i, layer in enumerate(self.field_decoder):
            out_decoder = layer(out_decoder)
            print_stats(f'field_decoder[{i}]', out_decoder)
        decoded = out_decoder.squeeze(-1)  # [batch, num_output_nodes]
        print_stats('decoded', decoded)
        if debug:
            self._debug_printed = True
        # 输出形状: (batch, num_output_nodes)
        return decoded, physical_params

# ======================
# 4. 模型训练与评估
# ======================

# 初始化模型
num_sensors = len(sensor_positions)
num_output_nodes = len(x_positions)
model = GlobalFieldPredictor(num_sensors, num_output_nodes, time_steps=40)
print(model)

# 训练参数
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
num_epochs = 100
batch_size = 32

# 创建数据加载器
train_dataset = TensorDataset(X_train, y_train[:, -1, :])  # 预测最后一帧
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 训练循环
train_losses = []
val_losses = []
alpha_errors = []

first_batch = True
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    epoch_alpha_error = 0.0
    
    for batch_X, batch_y in train_loader:
        if first_batch:
            def print_stats(name, tensor):
                print(f"[BATCH DEBUG] {name}: shape={tensor.shape}, min={tensor.min().item():.4e}, max={tensor.max().item():.4e}, has_nan={torch.isnan(tensor).any().item()}, has_inf={torch.isinf(tensor).any().item()}")
            print_stats('batch_X', batch_X)
            print_stats('batch_y', batch_y)
            first_batch = False
        optimizer.zero_grad()
        
        # 进行预测
        outputs, alpha_preds = model(batch_X)
        
        # 检查数值异常
        if torch.isnan(outputs).any():
            print('outputs contains nan')
        if torch.isnan(batch_y).any():
            print('batch_y contains nan')
        if torch.isinf(outputs).any():
            print('outputs contains inf')
        if torch.isinf(batch_y).any():
            print('batch_y contains inf')
        
        # 计算损失
        loss = criterion(outputs, batch_y)
        
        # 物理参数估计损失（模拟热扩散系数）
        # 注意：在实际应用中，我们需要真实参数值，这里仅用于演示
        # 创建简化的热扩散系数真值（随机值）
        alpha_target = torch.randn_like(alpha_preds) * 0.05 + 0.1
        alpha_loss = F.mse_loss(alpha_preds, alpha_target)
        
        # 总损失
        total_loss = loss + alpha_loss * 0.5  # 加权组合
        
        # 反向传播和优化
        total_loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * batch_X.size(0)
        epoch_alpha_error += alpha_loss.item() * batch_X.size(0)
    
    # 验证损失
    model.eval()
    with torch.no_grad():
        outputs, _ = model(X_test)
        val_loss = criterion(outputs, y_test[:, -1, :]).item()
    
    # 记录损失
    train_loss = epoch_loss / len(X_train)
    val_losses.append(val_loss)
    train_losses.append(train_loss)
    alpha_errors.append(epoch_alpha_error / len(X_train))
    
    # 学习率调度
    scheduler.step(val_loss)
    
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Alpha Error: {alpha_errors[-1]:.6f}")

# 绘制损失曲线
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='训练损失')
plt.plot(val_losses, label='验证损失')
plt.xlabel('Epoch')
plt.ylabel('损失 (MSE)')
plt.title('训练和验证损失')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(alpha_errors, 'r-')
plt.xlabel('Epoch')
plt.ylabel('Alpha参数误差')
plt.title('物理参数估计误差')
plt.grid(True)
plt.tight_layout()
pic_dir = ensure_pic_dir()
plt.savefig(os.path.join(pic_dir, 'training_curves.png'), dpi=300)
plt.show()

# ======================
# 5. 全局场预测可视化
# ======================

# 选择测试样本进行可视化
test_idx = np.random.randint(0, len(X_test))
sample_X = X_test[test_idx:test_idx+1]
sample_y = y_test[test_idx:test_idx+1]

# 进行预测
model.eval()
with torch.no_grad():
    pred_field, estimated_alpha = model(sample_X)

# 获取数据
sensor_data = sample_X[0].numpy()
true_field = sample_y[0, -1].numpy()  # 最后一帧
pred_field = pred_field[0].numpy()

# 创建可视化
plt.figure(figsize=(12, 6))
time_steps = np.arange(sensor_data.shape[0])

# 传感器位置和时间序列图
plt.subplot(2, 2, 1)
for i in range(sensor_data.shape[1]):
    plt.plot(time_steps, sensor_data[:, i], label=f"Sensor {i+1} (x={sensor_positions[i]:.1f})")
plt.xlabel('时间步')
plt.ylabel('温度')
plt.title('传感器时间序列数据')
plt.legend(fontsize=8)
plt.grid(True)

# 全场预测对比
plt.subplot(2, 2, 2)
plt.plot(x_positions, true_field, 'b-', linewidth=2, label='真实全场')
plt.plot(x_positions, pred_field, 'r--', linewidth=2, label='预测全场')
plt.scatter([sensor_positions[i] for i in range(len(sensor_positions))], 
            sensor_data[-1], color='green', s=70, zorder=10, label='传感器数据')
plt.xlabel('位置')
plt.ylabel('温度')
plt.title(f'全局场预测对比 (时间步={len(time_steps)-1})')
plt.legend()
plt.grid(True)

# 预测误差分布
error = np.abs(true_field - pred_field)
plt.subplot(2, 2, 3)
plt.plot(x_positions, error, 'm-', linewidth=2)
plt.fill_between(x_positions, 0, error, color='magenta', alpha=0.3)
plt.xlabel('位置')
plt.ylabel('绝对误差')
plt.title('全场预测误差分布')
plt.grid(True)

# 重要区域放大
plt.subplot(2, 2, 4)
focus_start, focus_end = 0.3, 0.6
mask = (x_positions >= focus_start) & (x_positions <= focus_end)
plt.plot(x_positions[mask], true_field[mask], 'b-', linewidth=2, label='真实场')
plt.plot(x_positions[mask], pred_field[mask], 'r--', linewidth=2, label='预测场')
plt.scatter([sensor_positions[i] for i in range(len(sensor_positions)) if focus_start <= sensor_positions[i] <= focus_end], 
            [sensor_data[-1][i] for i in range(len(sensor_positions)) if focus_start <= sensor_positions[i] <= focus_end], 
            color='green', s=70, zorder=10, label='传感器')

plt.xlabel('位置')
plt.ylabel('温度')
plt.title(f'关键区域放大 [{focus_start:.1f}, {focus_end:.1f}]')
plt.legend()
plt.grid(True)

plt.tight_layout()
pic_dir = ensure_pic_dir()
plt.savefig(os.path.join(pic_dir, 'global_field_prediction.png'), dpi=300)
plt.show()

# 量化评估指标
mse = mean_squared_error(true_field, pred_field)
r2 = r2_score(true_field, pred_field)
max_error = np.max(error)
avg_error = np.mean(error)

print(f"全局预测性能评估:")
print(f" - 均方误差(MSE): {mse:.5f}")
print(f" - R²分数: {r2:.4f}")
print(f" - 最大绝对误差: {max_error:.4f}")
print(f" - 平均绝对误差: {avg_error:.4f}")
print(f" - 物理参数估计值: {estimated_alpha.item():.4f} (真值≈{alphas[test_idx, -1]:.4f})")

# ======================
# 6. 时间演化预测
# ======================

# 选择一个样本进行时间演化预测
dynamic_idx = np.random.randint(0, len(X_test))
dynamic_X = X_test[dynamic_idx:dynamic_idx+1]
dynamic_y = y_test[dynamic_idx]

# 存储预测值
dynamic_preds = []

# 逐步预测
model.eval()
with torch.no_grad():
    for t in range(10, 40, 5):  # 从第10步开始预测
        # 使用到时间步t的传感器数据
        current_X = dynamic_X[:, :t, :]
        # 补齐到40步
        if current_X.shape[1] < 40:
            pad_len = 40 - current_X.shape[1]
            pad = current_X[:, -1:, :].repeat(1, pad_len, 1)
            current_X = torch.cat([current_X, pad], dim=1)
        # 预测t时刻的全场
        pred, _ = model(current_X)
        dynamic_preds.append(pred.numpy()[0])

# 创建时间演化图
plt.figure(figsize=(10, 8))
time_points = [10, 15, 20, 25, 30, 35]

for i, t in enumerate(time_points):
    plt.subplot(2, 3, i+1)
    true_field = dynamic_y[t].numpy()
    pred_field = dynamic_preds[i]
    
    plt.plot(x_positions, true_field, 'b-', label='真实场')
    plt.plot(x_positions, pred_field, 'r--', label='预测场')
    plt.scatter(sensor_positions, dynamic_X[0, t, :].numpy(), 
               color='green', s=30, zorder=10)
    
    plt.title(f'时间步={t}')
    plt.ylim(0, 2.5)
    plt.grid(True)
    
    if i == 0:
        plt.legend(loc='upper right')

plt.suptitle('不同时间步的全局场预测', fontsize=16)
plt.tight_layout(rect=(0, 0, 1, 0.97))
pic_dir = ensure_pic_dir()
plt.savefig(os.path.join(pic_dir, 'time_evolution_prediction.png'), dpi=300)
plt.show()

print("演示完成! 查看保存的图像以分析全局预测结果")