import numpy as np
from scipy.integrate import solve_ivp

# ===== 训练数据：显式存储时间标签 =====
class TrainingDataset:
    """带时间戳的训练数据集"""
    def __init__(self):
        self.time_stamps = []  # 时间标签
        self.snapshots = []    # 物理状态
    
    def add_snapshot(self, t, state):
        """添加带时间戳的快照"""
        self.time_stamps.append(t)
        self.snapshots.append(state)
        
    def get_last(self):
        """获取最后一个时间点和状态"""
        return self.time_stamps[-1], np.array(self.snapshots[-1])

# 创建数据集并填充0-5秒数据
dataset = TrainingDataset()
for t in np.linspace(0, 5, 500):
    # 模拟真实物理状态(这里用简单函数替代CFD/有限元结果)
    state = np.array([np.exp(-0.1*t)*np.sin(3*t), 0.5*np.cos(2*t)])
    dataset.add_snapshot(t, state)

# ===== POD处理（仍然不感知绝对时间）=====
snapshot_matrix = np.array(dataset.snapshots).T
# print(dataset.time_stamps)
U, s, _ = np.linalg.svd(snapshot_matrix, full_matrices=False)
modes = U[:, :2]  # 取前2个模态

# ===== 关键：从数据集获取最后时刻 =====
last_time, last_state = dataset.get_last()
print(f"⚠️ 重要提示：POD模型不知道时间，但我们记录最后快照时间={last_time}s")

# ===== 预测引擎（时间感知）=====
class PredictiveEngine:
    def __init__(self, modes, physics_model, start_t, start_state):
        self.modes = modes
        self.model = physics_model  # 物理规律模型
        self.current_time = start_t  # 必须显式传入起始时间
        self.current_coeffs = modes.T @ start_state  # 起始状态系数
        
    def go_to_time(self, target_t):
        """推进到指定时间点"""
        time_jump = target_t - self.current_time
        if time_jump <= 0:
            raise ValueError("只能预测未来时间!")
        
        # 在低维空间解微分方程
        def dynamics(t, a):
            return self.model @ a  # da/dt = f(a)
            
        solution = solve_ivp(dynamics, [0, time_jump],
                             self.current_coeffs, t_eval=[time_jump])
        
        # 更新时间状态
        self.current_coeffs = solution.y[:, -1]
        self.current_time = target_t
        
        # 重构物理场
        return self.modes @ self.current_coeffs

# ===== 示例物理模型（线性假设）=====
# 注意：这个模型是通过早期数据拟合的物理规律
# 但它只描述状态变化率，不包含绝对时间信息
physics_model = np.array([[-0.2, 0.1], 
                         [0.05, -0.3]])

# ===== 执行预测 =====
engine = PredictiveEngine(
    modes=modes,
    physics_model=physics_model,
    start_t=last_time,      # 显式传入5.0s
    start_state=last_state  # 显式传入5.0s状态
)

# 用户指定目标时间
for target in [5.5, 6.0, 10.0]:  # 可以尝试任意未来时间
    try:
        predicted = engine.go_to_time(target)
        print(f"\n🚀 已抵达 {target}s: 状态=[{predicted[0]:.3f}, {predicted[1]:.3f}]")
    except ValueError as e:
        print(f"\n❌ 错误请求: {target}s - {str(e)}")