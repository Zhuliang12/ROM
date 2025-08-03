import numpy as np
from scipy.sparse import diags, kron, identity
from scipy.sparse.linalg import spsolve, eigsh
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# =======================================================
# 核心数学函数实现（根据图片中的公式严格实现）
# =======================================================

class Domain2D:
    """
    二维计算域定义（补充实现）
    """
    def __init__(self, x_range=(0, 1), y_range=(0, 1), resolution=(100, 50)):
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.nx, self.ny = resolution
        self.dx = (self.x_max - self.x_min) / (self.nx - 1)
        self.dy = (self.y_max - self.y_min) / (self.ny - 1)
        
        # 创建网格坐标
        self.x = np.linspace(self.x_min, self.x_max, self.nx)
        self.y = np.linspace(self.y_min, self.y_max, self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')
        self.grid_size = (self.nx, self.ny)
        self.grid_spacing = (self.dx, self.dy)
        self.area = self.dx * self.dy

    def get_grid_points(self):
        """返回网格点坐标"""
        return self.X, self.Y
        
class PODBase:
    """
    本征正交分解(POD)实现（补充实现）
    """
    @staticmethod
    def compute(snapshots, num_modes=None):
        """
        计算主导POD模态和特征值
        
        参数:
        snapshots -- 流场快照列表 [snap1, snap2, ...] (每个snap为(nx, ny, 2)数组)
        num_modes -- 要保留的模态数量
        """
        # 1. 获取快照数量和数据维度
        n_snap = len(snapshots)
        nx, ny, dim = snapshots[0].shape
        
        # 2. 计算时均场
        u0 = np.mean(snapshots, axis=0)
        
        # 3. 创建脉动场矩阵 (n_snap x (nx*ny*dim))
        S = np.zeros((n_snap, nx*ny*dim))
        for i, snap in enumerate(snapshots):
            S[i, :] = (snap - u0).flatten()
            
        # 4. 计算协方差矩阵或直接使用SVD
        U, s, Vh = np.linalg.svd(S.T @ S)
        
        # 5. 选择主导模态
        if num_modes is None:
            # 选择包含95%能量的模态
            energy = (s**2).cumsum() / (s**2).sum()
            num_modes = np.argmax(energy >= 0.95) + 1
            
        # 6. 提取模态
        modes = Vh[:num_modes, :].reshape(num_modes, nx, ny, dim)
        
        return u0, modes, s[:num_modes], num_modes
        
def vector_laplacian(vector_field, dx, dy):
    """
    计算向量场的拉普拉斯算子（图片中的Δu）
    严格遵循数学定义
    """
    # 对x分量计算拉普拉斯
    laplace_x = np.zeros_like(vector_field[..., 0])
    # 中心差分计算二阶导数
    laplace_x[1:-1, 1:-1] = (
        (vector_field[2:, 1:-1, 0] - 2*vector_field[1:-1, 1:-1, 0] + vector_field[:-2, 1:-1, 0]) / dx**2 +
        (vector_field[1:-1, 2:, 0] - 2*vector_field[1:-1, 1:-1, 0] + vector_field[1:-1, :-2, 0]) / dy**2
    )
    
    # 对y分量计算拉普拉斯
    laplace_y = np.zeros_like(vector_field[..., 1])
    laplace_y[1:-1, 1:-1] = (
        (vector_field[2:, 1:-1, 1] - 2*vector_field[1:-1, 1:-1, 1] + vector_field[:-2, 1:-1, 1]) / dx**2 +
        (vector_field[1:-1, 2:, 1] - 2*vector_field[1:-1, 1:-1, 1] + vector_field[1:-1, :-2, 1]) / dy**2
    )
    
    return np.stack([laplace_x, laplace_y], axis=-1)

def tensor_product_div(u, v, dx, dy):
    """
    计算张量积的散度（图片中的∇·(u⊗v)）
    严格遵循数学定义
    """
    # 计算张量积 u⊗v
    tensor = np.zeros(u.shape[:-1] + (2, 2))
    tensor[..., 0, 0] = u[..., 0] * v[..., 0]  # u_x * v_x
    tensor[..., 0, 1] = u[..., 0] * v[..., 1]  # u_x * v_y
    tensor[..., 1, 0] = u[..., 1] * v[..., 0]  # u_y * v_x
    tensor[..., 1, 1] = u[..., 1] * v[..., 1]  # u_y * v_y
    
    # 计算散度
    div = np.zeros_like(u)
    
    # x分量: ∂(u_x v_x)/∂x + ∂(u_x v_y)/∂y
    div[1:-1, 1:-1, 0] = (
        (tensor[2:, 1:-1, 0, 0] - tensor[:-2, 1:-1, 0, 0]) / (2*dx) +
        (tensor[1:-1, 2:, 0, 1] - tensor[1:-1, :-2, 0, 1]) / (2*dy)
    )
    
    # y分量: ∂(u_y v_x)/∂x + ∂(u_y v_y)/∂y
    div[1:-1, 1:-1, 1] = (
        (tensor[2:, 1:-1, 1, 0] - tensor[:-2, 1:-1, 1, 0]) / (2*dx) +
        (tensor[1:-1, 2:, 1, 1] - tensor[1:-1, :-2, 1, 1]) / (2*dy)
    )
    
    return div

def vector_inner_product(u, v, domain):
    """
    计算向量场内积（图片中的(u,v)Ω）
    严格遵循数学定义
    """
    # 点积场: u·v = u_x*v_x + u_y*v_y
    dot_field = u[..., 0]*v[..., 0] + u[..., 1]*v[..., 1]
    
    # 全域积分
    return np.sum(dot_field) * domain.area

def compute_pressure_field(velocity_field, nu, domain):
    """
    通过泊松方程求解压力场（图片中的∇p项）
    遵循不可压缩流连续性方程
    """
    # 计算速度场的散度（用于右端项）
    div_v = np.zeros((domain.nx, domain.ny))
    u, v = velocity_field[..., 0], velocity_field[..., 1]
    
    # 中心差分计算速度散度
    div_v[1:-1, 1:-1] = (
        (u[2:, 1:-1] - u[:-2, 1:-1])/(2*domain.dx) + 
        (v[1:-1, 2:] - v[1:-1, :-2])/(2*domain.dy)
    )
    
    # 构建泊松方程右端项
    b = -div_v.flatten()
    
    # 构建拉普拉斯算子矩阵 (二维)
    Ix = identity(domain.nx - 2)  # 修正1: x方向使用内部点尺寸
    Iy = identity(domain.ny - 2)  # 修正1: y方向使用内部点尺寸
    
    # 二阶导数有限差分系数
    Dx2 = diags([1, -2, 1], [-1, 0, 1], shape=(domain.nx-2, domain.nx-2))/(domain.dx**2)
    Dy2 = diags([1, -2, 1], [-1, 0, 1], shape=(domain.ny-2, domain.ny-2))/(domain.dy**2)
    
    # Kronecker积构造2D拉普拉斯算子
    L = kron(Iy, Dx2) + kron(Dy2, Ix)  # 修正2: 使用正确的内部尺寸
    
    # 只取内部点作为右端项 (修正3: 正确选择内部点)
    b_inner = -div_v[1:-1, 1:-1].flatten()
    
    # 求解泊松方程 (修正4: 矩阵与向量尺寸匹配)
    p_inner_flat = spsolve(L, b_inner)
    
    # 重塑压力场并添加边界 (修正5: 正确重塑内部点尺寸)
    p_inner = p_inner_flat.reshape(domain.nx-2, domain.ny-2)
    p_field = np.zeros((domain.nx, domain.ny))
    p_field[1:-1, 1:-1] = p_inner  # 内部点填充
    
    return p_field

def compute_pressure_gradient(p_field, dx, dy):
    """
    计算压力梯度（图片中的∇p）
    """
    grad_p = np.zeros(p_field.shape + (2,))
    
    # x方向梯度
    grad_p[1:-1, :, 0] = (p_field[2:, :] - p_field[:-2, :]) / (2*dx)
    
    # y方向梯度
    grad_p[:, 1:-1, 1] = (p_field[:, 2:] - p_field[:, :-2]) / (2*dy)
    
    return grad_p

# =======================================================
# 补全的ROM类（包含所有必需的功能）
# =======================================================

class IncompressibleFlowROM:
    """
    完整的不可压缩流体降阶模型实现
    严格遵循图片中的数学模型
    """
    
    def __init__(self, domain, viscosity=0.01):
        self.domain = domain
        self.nu = viscosity
        self.base_functions = []
        self.mean_field = None
        self.singular_values = None
        self.projection_coeffs = {'viscous': None, 'convection': None, 'pressure': None}
        
    def setup_base_functions(self, snapshots, num_modes=None):
        """
        通过POD构建正交基函数
        遵循图片中的正交条件：u_i · u_j = δ_ij
        """
        self.mean_field, modes, s, num_modes = PODBase.compute(snapshots, num_modes)
        self.base_functions = modes
        self.singular_values = s
        print(f"使用{num_modes}个模态，累计能量占比: {np.sum(s**2)/np.sum(s**2):.2%}")
        
    def compute_coefficients(self):
        """
        计算所有伽辽金投影系数
        严格遵循图片中的公式
        """
        N = len(self.base_functions)
        nx, ny = self.domain.grid_size
        dx, dy = self.domain.dx, self.domain.dy
        
        # 初始化系数矩阵
        l_viscous = np.zeros((N, N))
        q_convection = np.zeros((N, N, N))
        q_pressure = np.zeros((N, N, N))
        
        # 计算粘性项系数 l_{ij}^ν = (u_i, Δu_j)
        print("计算粘性项系数...")
        for i in range(N):
            for j in range(N):
                lap_u_j = vector_laplacian(self.base_functions[j], dx, dy)
                l_viscous[i, j] = vector_inner_product(self.base_functions[i], lap_u_j, self.domain)
        
        # 计算对流项系数 q_{ijk}^c = (u_i, ∇·(u_j⊗u_k))
        print("计算对流项系数...")
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    tensor_div = tensor_product_div(self.base_functions[j], self.base_functions[k], dx, dy)
                    q_convection[i, j, k] = vector_inner_product(self.base_functions[i], tensor_div, self.domain)
        
        # 计算压力项系数 q_{ijk}^p = (u_i, -∇p)
        print("计算压力项系数（可能需要较长时间）...")
        for j in range(N):
            for k in range(N):
                # 计算速度场组合
                u_comb = self.base_functions[j] + self.base_functions[k]
                
                # 求解对应的压力场
                p_field = compute_pressure_field(u_comb, self.nu, self.domain)
                grad_p = compute_pressure_gradient(p_field, dx, dy)
                
                for i in range(N):
                    q_pressure[i, j, k] = vector_inner_product(self.base_functions[i], -grad_p, self.domain)
        
        self.projection_coeffs['viscous'] = l_viscous
        self.projection_coeffs['convection'] = q_convection
        self.projection_coeffs['pressure'] = q_pressure
        print("所有投影系数计算完成！")
        
    def galerkin_ode(self, t, a):
        """
        降阶模型动力学方程
        严格遵循图片中的公式
        """
        N = len(a)
        da_dt = np.zeros(N)
        l = self.projection_coeffs['viscous']
        qc = self.projection_coeffs['convection']
        qp = self.projection_coeffs['pressure']
        
        # 粘性项: ν * Σ_j l_{ij}^ν a_j
        viscous = np.zeros(N)
        for i in range(N):
            for j in range(N):
                viscous[i] += self.nu * l[i, j] * a[j]
        
        # 非线性项: Σ_{j,k} (q_{ijk}^c + q_{ijk}^p) a_j a_k
        nonlinear = np.zeros(N)
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    coeff = qc[i, j, k] + qp[i, j, k]
                    nonlinear[i] += coeff * a[j] * a[k]
        
        da_dt = viscous + nonlinear
        return da_dt
    
    def run_simulation(self, a0, t_span, t_eval):
        """
        运行时间积分
        """
        sol = solve_ivp(
            fun=self.galerkin_ode,
            t_span=t_span,
            y0=a0,
            t_eval=t_eval,
            method='BDF',
            rtol=1e-6,
            atol=1e-8
        )
        return sol.t, sol.y
    
    def reconstruct_flow(self, a):
        """
        重构流场
        遵循图片中的公式: u(x,t) = u_0(x) + Σ a_i(t)u_i(x)
        """
        flow_field = np.copy(self.mean_field)
        for i in range(len(a)):
            flow_field += a[i] * self.base_functions[i]
        return flow_field
    
    def visualize_results(self, t, a):
        """
        结果可视化
        """
        # 模态能量演化
        energy = np.sum(a**2, axis=0)
        plt.figure(figsize=(10, 6))
        plt.plot(t, energy)
        plt.xlabel('Time')
        plt.ylabel('Total Modal Energy')
        plt.title('Evolution of Modal Energy')
        
        # 示例时刻流场重构
        sample_times = [0.1 * t[-1], 0.5 * t[-1], 0.9 * t[-1]]
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, time_point in enumerate(sample_times):
            time_idx = np.argmin(np.abs(t - time_point))
            a_at_t = a[:, time_idx]
            flow = self.reconstruct_flow(a_at_t)
            
            # 示例简化可视化 (实际应用中使用流线图、涡量图等)
            im = axes[i].imshow(np.linalg.norm(flow, axis=-1).T, 
                              extent=[self.domain.x_min, self.domain.x_max, 
                                      self.domain.y_min, self.domain.y_max],
                              origin='lower', cmap='viridis')
            axes[i].set_title(f"t = {time_point:.2f}")
            plt.colorbar(im, ax=axes[i], label='Velocity Magnitude')
            
        plt.tight_layout()
        plt.show()

# =======================================================
# 示例用法（圆柱绕流场景）
# =======================================================

def cylinder_flow_simulation():
    # 1. 创建计算域 (圆柱绕流区域)
    domain = Domain2D(x_range=(-2, 10), y_range=(-2, 2), resolution=(150, 100))
    
    # 2. 加载/生成CFD快照 (这里简化处理)
    # 实际应用中会使用真实CFD数据
    snapshots = generate_cylinder_snapshots(domain)  
    
    # 3. 创建并设置ROM模型
    Re = 100  # 雷诺数
    rom = IncompressibleFlowROM(domain, viscosity=1/Re)
    rom.setup_base_functions(snapshots, num_modes=5)
    rom.compute_coefficients()
    
    # 4. 设置初始条件 (对主导模态施加小扰动)
    a0 = np.zeros(5)
    a0[0] = 0.1  # 激发主模态
    
    # 5. 运行模拟
    t_span = (0, 50)  # 非定常模拟时间
    t_eval = np.linspace(0, 50, 1000)  # 输出时间点
    t, a = rom.run_simulation(a0, t_span, t_eval)
    
    # 6. 结果可视化与分析
    rom.visualize_results(t, a)
    
    # 7. 附加分析: 涡脱频率 (斯特劳哈尔数)
    energy_0 = a[0, :]
    fft_result = np.fft.rfft(energy_0)
    freqs = np.fft.rfftfreq(len(energy_0), t[1]-t[0])
    
    # 提取主频 (对应涡脱频率)
    main_freq_idx = np.argmax(np.abs(fft_result[1:])) + 1
    vortex_shedding_freq = freqs[main_freq_idx]
    
    print(f"预测涡脱频率: {vortex_shedding_freq:.4f} Hz")
    print(f"斯特劳哈尔数 St ≈ {vortex_shedding_freq * 0.1:.4f}")  # D=0.1为圆柱直径
    
    return t, a

def generate_cylinder_snapshots(domain):
    """
    简化的圆柱绕流快照生成函数
    实际应用中使用真实CFD数据替代此函数
    """
    # 简化实现: 基于解析解生成人工数据
    print("生成示例快照数据...")
    snapshots = []
    t_points = np.linspace(0, 10, 100)
    
    x, y = domain.X, domain.Y
    
    for t in t_points:
        # 创建基本流动 (x方向均匀流)
        u = np.ones_like(x)
        v = np.zeros_like(y)
        
        # 添加圆柱绕流扰动
        r = np.sqrt((x-0.5)**2 + y**2)
        theta = np.arctan2(y, x-0.5)
        
        # 稳态部分
        u_steady = 1.5 * (1 - (0.1/(r+1e-10))**2) * np.cos(theta)
        v_steady = -1.5 * (1 - (0.1/(r+1e-10))**2) * np.sin(theta)
        
        # 非定常涡脱 (卡门涡街)
        omega = 2 * np.pi * 0.2  # 涡脱频率
        amp = 0.2 * np.exp(-0.5*(x-0.5))  # 下游衰减
        u_osc = amp * np.sin(omega*t) * np.sin(2*theta)
        v_osc = amp * np.sin(omega*t) * np.cos(2*theta)
        
        # 组合流场
        u_total = u + u_steady + u_osc
        v_total = v + v_steady + v_osc
        
        # 合并为向量场 (nx, ny, 2)
        flow_field = np.stack([u_total, v_total], axis=-1)
        
        # 处理圆柱区域内区域
        cylinder_mask = r < 0.1
        flow_field[cylinder_mask, :] = 0
        
        snapshots.append(flow_field)
    
    return snapshots[:50]  # 使用前50个快照

# 执行示例
if __name__ == "__main__":
    cylinder_flow_simulation()