# ===========================================
# 导入区
# ===========================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from matplotlib.animation import FuncAnimation
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import time
import os
import joblib
from functools import partial
from scipy.integrate import solve_ivp
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ===========================================
# 全局参数区
# ===========================================
np.random.seed(42)
t_start = 0.0    # 开始时间 (s)
t_end = 10.0     # 结束时间 (s)
n_timesteps = 50  # 时间步数

# ===========================================
# 类定义区
# ===========================================
class IncrementalPOD:
    """增量式POD计算器"""
    def __init__(self, n_features, max_rank=100):
        self.n_features = n_features
        self.max_rank = max_rank
        self.U = np.zeros((n_features, max_rank))
        self.S = np.zeros(max_rank)
        self.VT = np.zeros((max_rank, 0))
        self.n_snapshots = 0
        self.energy = 0.0
        self.total_energy = 0.0
    def add_snapshot(self, snapshot):
        self.n_snapshots += 1
        v_new = snapshot.copy()
        for j in range(min(self.n_snapshots-1, self.max_rank)):
            r = np.dot(self.U[:, j], v_new)
            v_new -= r * self.U[:, j]
        sigma_new = np.linalg.norm(v_new)
        if sigma_new > 1e-10 and self.n_snapshots <= self.max_rank:
            col = self.n_snapshots - 1
            if col < self.max_rank:
                self.U[:, col] = v_new / sigma_new
                self.S[col] = sigma_new
                new_vt = np.zeros((self.max_rank, self.n_snapshots))
                new_vt[:self.VT.shape[0], :self.VT.shape[1]] = self.VT
                self.VT = new_vt
                self.VT[col, col] = 1.0
        self.total_energy += np.dot(snapshot, snapshot)
        self.energy = np.cumsum(self.S**2) / self.total_energy
    def truncate(self, energy_threshold=0.999):
        if self.n_snapshots == 0:
            return np.array([]), np.array([]), 0
        n_modes = np.argmax(self.energy >= energy_threshold) + 1
        n_modes = min(n_modes, self.n_snapshots)
        U_trunc = self.U[:, :n_modes]
        S_trunc = self.S[:n_modes]
        return U_trunc, S_trunc, n_modes

class GaussianProcessROM:
    """高斯过程回归降阶模型"""
    def __init__(self, n_modes):
        self.gp_models = [None] * n_modes
        self.n_modes = n_modes
        self.param_mins = None
        self.param_maxs = None
        self.pod_modes = None
    def fit(self, snapshot_params, pod_coeffs):
        self.param_mins = np.min(snapshot_params, axis=0)
        self.param_maxs = np.max(snapshot_params, axis=0)
        X = (snapshot_params - self.param_mins) / (self.param_maxs - self.param_mins)
        kernel = 1.0 * RBF(length_scale=[1.0]*X.shape[1]) + WhiteKernel(noise_level=0.1)
        for i in tqdm(range(self.n_modes), desc="训练高斯过程模型"):
            y = pod_coeffs[i, :]
            self.gp_models[i] = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
            self.gp_models[i].fit(X, y)
    def predict(self, params, t):
        input_vector = np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature'], 
            t
        ])
        normalized_input = (input_vector - self.param_mins) / (self.param_maxs - self.param_mins)
        pred_coeffs = np.zeros(self.n_modes)
        for i, gp_model in enumerate(self.gp_models):
            pred_coeffs[i] = gp_model.predict(normalized_input.reshape(1, -1))[0]
        reconstructed_vector = self.pod_modes @ pred_coeffs
        return reconstructed_vector.reshape((40, 40))
    def save(self, filepath):
        joblib.dump({
            'gp_models': self.gp_models,
            'param_mins': self.param_mins,
            'param_maxs': self.param_maxs,
            'pod_modes': self.pod_modes,
            'n_modes': self.n_modes
        }, filepath)
    @classmethod
    def load(cls, filepath):
        data = joblib.load(filepath)
        model = cls(data['n_modes'])
        model.gp_models = data['gp_models']
        model.param_mins = data['param_mins']
        model.param_maxs = data['param_maxs']
        model.pod_modes = data['pod_modes']
        return model
    # 实际数据预测方法
    def predict_real_data(self, params_dict, t):
        input_vector = np.array([
            params_dict['power'], 
            params_dict['V0'], 
            t
        ])
        normalized_input = (input_vector - self.param_mins) / (self.param_maxs - self.param_mins)
        pred_coeffs = np.zeros(self.n_modes)
        for i, gp_model in enumerate(self.gp_models):
            pred_coeffs[i] = gp_model.predict(normalized_input.reshape(1, -1))[0]
        reconstructed_vector = self.pod_modes @ pred_coeffs
        return reconstructed_vector.reshape((1206,))

class DynamicModeDecomposition:
    """动态模态分解增强模型"""
    def __init__(self, pod_modes, param_mins, param_maxs):
        self.pod_modes = pod_modes
        self.param_mins = param_mins
        self.param_maxs = param_maxs
        self.n_modes = pod_modes.shape[1]
        self.dmd_models = {}
    def train_for_params(self, params, time_series):
        norm_params = tuple((np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature']
        ]) - self.param_mins[:3]) / (self.param_maxs[:3] - self.param_mins[:3]))
        coeff_series = np.array([self.pod_modes.T @ field.flatten() for field in time_series])
        X = coeff_series[:-1].T
        Y = coeff_series[1:].T
        A = Y @ np.linalg.pinv(X)
        self.dmd_models[norm_params] = A
    def predict(self, params, initial_field, time_points):
        norm_params = tuple((np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature']
        ]) - self.param_mins[:3]) / (self.param_maxs[:3] - self.param_mins[:3]))
        if norm_params not in self.dmd_models:
            all_keys = np.array(list(self.dmd_models.keys()))
            norm_params_arr = np.array(norm_params)
            dists = np.linalg.norm(all_keys - norm_params_arr, axis=1)
            nearest_idx = np.argmin(dists)
            nearest_key = tuple(all_keys[nearest_idx])
            print(f"[警告] 未找到完全匹配的DMD模型,使用最近的参数: {nearest_key}")
            A = self.dmd_models[nearest_key]
        else:
            A = self.dmd_models[norm_params]
        a0 = self.pod_modes.T @ initial_field.flatten()
        predicted_fields = []
        a_current = a0
        for t in time_points:
            field = self.pod_modes @ a_current
            predicted_fields.append(field.reshape(initial_field.shape))
            a_current = A @ a_current
        return predicted_fields

class PhysicsCorrector:
    """物理约束校正器"""
    def __init__(self, n_points):
        self.n_points = n_points
        self.x = np.linspace(0, 4*np.pi, n_points)
        self.y = np.linspace(0, 2*np.pi, n_points)
        self.X, self.Y = np.meshgrid(self.x, self.y)
    def apply_boundary_constraints(self, field):
        field[0, :] = 0.0
        field[-1, :] = 0.0
        field[:, 0] = 0.0
        field[:, -1] = 0.0
        return field
    def apply_mass_conservation(self, field):
        total_mass = np.sum(field)
        if abs(total_mass) > 1e-6:
            field *= total_mass / np.sum(field)
        return field
    def correct(self, field):
        field = self.apply_boundary_constraints(field)
        field = self.apply_mass_conservation(field)
        return field

class AdaptiveSampler:
    """自适应参数采样器"""
    def __init__(self, param_ranges, error_estimator):
        self.param_ranges = param_ranges
        self.error_estimator = error_estimator
        self.sampled_points = []
        self.errors = []
    def initial_samples(self, n_samples):
        self.sampled_points, _ = latin_hypercube_sampling(n_samples, self.param_ranges)
        return self.sampled_points
    def get_next_samples(self, n_samples):
        param_grid = self.generate_param_grid(1000)
        estimated_errors = self.error_estimator(param_grid)
        sorted_indices = np.argsort(estimated_errors)[::-1]
        new_samples = []
        for idx in sorted_indices:
            candidate = {
                'viscosity': param_grid[idx, 0],
                'velocity': param_grid[idx, 1],
                'temperature': param_grid[idx, 2]
            }
            if not self.is_sampled(candidate):
                new_samples.append(candidate)
                self.sampled_points.append(candidate)
                if len(new_samples) >= n_samples:
                    break
        return new_samples
    def generate_param_grid(self, n_points):
        visc_samples = np.random.uniform(*self.param_ranges['viscosity'], n_points)
        vel_samples = np.random.uniform(*self.param_ranges['velocity'], n_points)
        temp_samples = np.random.uniform(*self.param_ranges['temperature'], n_points)
        return np.column_stack([visc_samples, vel_samples, temp_samples])
    def is_sampled(self, params):
        for sampled in self.sampled_points:
            if (abs(sampled['viscosity'] - params['viscosity']) < 1e-6 and
                abs(sampled['velocity'] - params['velocity']) < 1e-6 and
                abs(sampled['temperature'] - params['temperature']) < 1e-6):
                return True
        return False

# ===========================================
# 辅助函数区
# ===========================================
def parallel_data_generation(params_list, n_timesteps, n_points):
    results = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(generate_snapshot_data)(params, n_timesteps, n_points)
        for params in tqdm(params_list, desc="生成训练快照")
    )
    snapshots = []
    snapshot_params = []
    for res in results:
        snapshots.extend(res[0])
        snapshot_params.extend(res[1])
    return np.array(snapshots).T, np.array(snapshot_params)

def generate_snapshot_data(params, n_timesteps, n_points):
    snapshots = []
    params_list = []
    time_points = np.linspace(t_start, t_end, n_timesteps)
    for t in time_points:
        field = full_order_model(params, t, n_points)
        snapshots.append(field.flatten())
        params_list.append([params['viscosity'], params['velocity'], params['temperature'], t])
    return snapshots, params_list

def latin_hypercube_sampling(n_samples, param_ranges):
    param_names = list(param_ranges.keys())
    n_params = len(param_names)
    samples = np.zeros((n_samples, n_params))
    param_mins = np.array([param_ranges[name][0] for name in param_names])
    param_maxs = np.array([param_ranges[name][1] for name in param_names])
    for i in range(n_params):
        interval = np.linspace(0, 1, n_samples + 1)
        rand_points = np.random.uniform(interval[:-1], interval[1:], n_samples)
        samples[:, i] = np.random.permutation(rand_points)
    samples = param_mins + samples * (param_maxs - param_mins)
    param_samples = []
    for i in range(n_samples):
        param_dict = {}
        for j, name in enumerate(param_names):
            param_dict[name] = samples[i, j]
        param_samples.append(param_dict)
    return param_samples, param_names

def full_order_model(params, t, n_points):
    visc = params['viscosity']
    vel = params['velocity']
    temp = params['temperature']
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.linspace(0, 2*np.pi, n_points)
    X, Y = np.meshgrid(x, y)
    vortex_strength = 1.0 / (visc * 50)
    vortex_x = 2*np.pi * (0.5 + 0.3*np.sin(0.8*t))
    vortex_y = np.pi * (0.7 + 0.3*np.cos(0.6*t))
    vortex = vortex_strength * np.exp(-((X - vortex_x)**2 + (Y - vortex_y)**2)/0.5)
    flow = vel * (0.5 + 0.5*np.sin(0.3*X) * np.cos(0.2*Y))
    norm_temp = (temp - 293) / 80
    temp_field = norm_temp * (0.5*np.sin(0.5*X + 0.3*t) + 0.3*np.cos(0.4*Y - 0.2*t))
    boundary_effect = np.minimum(np.exp(-0.1*visc*X), np.exp(-0.1*visc*(4*np.pi - X)))
    field = (vortex * flow) + temp_field + boundary_effect
    field += 0.1 * np.random.randn(n_points, n_points)
    return field

def simple_error_estimator(param_grid):
    return np.random.rand(param_grid.shape[0])

def train_dmd_enhancement(rom_model, train_params, n_timesteps, n_points):
    dmd_model = DynamicModeDecomposition(
        rom_model.pod_modes,
        rom_model.param_mins[:3],
        rom_model.param_maxs[:3]
    )
    time_points = np.linspace(t_start, t_end, n_timesteps)
    for params in tqdm(train_params, desc="训练DMD模型"):
        time_series = []
        for t in time_points:
            field = rom_model.predict(params, t)
            time_series.append(field)
        dmd_model.train_for_params(params, time_series)
    return dmd_model

def predict_with_enhancement(model, params, initial_field, time_points):
    predicted_fields = model['dmd'].predict(params, initial_field, time_points)
    corrected_fields = [model['corrector'].correct(field) for field in predicted_fields]
    return corrected_fields

def train_with_real_data():
    import pandas as pd
    import glob
    import re
    print("=== 开始使用实际数据训练POD/ROM模型 ===")
    snapshots = []
    snapshot_params = []
    csv_files = glob.glob('heat_sample/POD_WENTAI/双输入参数瞬态数据/csv/*.csv')
    txt_files = glob.glob('heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/*.txt')
    if not csv_files or not txt_files:
        print("错误: 未找到数据文件")
        return None, None
    print(f"找到 {len(csv_files)} 个CSV文件和 {len(txt_files)} 个TXT文件")
    def parse_param_list(param_line, power_value):
        pattern = r'V0=([0-9.]+),T \(K\) @ t=([0-9.]+)'
        matches = re.findall(pattern, param_line)
        param_list = []
        for V0, t in matches:
            param_list.append([power_value, float(V0), float(t)])
        return param_list
    for csv_file, txt_file in zip(csv_files, txt_files):
        print(f"处理文件: {csv_file}")
        power_matches = re.findall(r'(\d+)', csv_file)
        if power_matches:
            power_value = float(power_matches[-1])
        else:
            print(f"警告: 文件名中未找到功率数值: {csv_file}")
            continue
        try:
            with open(txt_file, encoding='utf-8') as f:
                lines = f.readlines()
            param_line = lines[8]
            param_list = parse_param_list(param_line, power_value)
            data = pd.read_csv(csv_file, header=None).values
            data = data[:, 3:]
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
    snapshots_matrix = np.hstack(snapshots)
    snapshot_params = np.array(snapshot_params)
    print(f"数据加载完成:")
    print(f"  快照矩阵形状: {snapshots_matrix.shape}")
    print(f"  参数矩阵形状: {snapshot_params.shape}")
    print(f"  参数范围:")
    print(f"    功率: [{snapshot_params[:, 0].min():.0f}, {snapshot_params[:, 0].max():.0f}]")
    print(f"    V0: [{snapshot_params[:, 1].min():.3f}, {snapshot_params[:, 1].max():.3f}]")
    print(f"    时间: [{snapshot_params[:, 2].min():.3f}, {snapshot_params[:, 2].max():.3f}]")
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=min(100, snapshots_matrix.shape[1]), random_state=42)
    pod_coeffs = svd.fit_transform(snapshots_matrix.T)
    pod_modes = svd.components_.T
    singular_values = svd.singular_values_
    print(f"POD模态计算完成:")
    print(f"  模态数: {pod_modes.shape[1]}")
    print(f"  模态形状: {pod_modes.shape}")
    energy_ratio = np.cumsum(singular_values**2) / np.sum(singular_values**2)
    n_modes_99 = np.argmax(energy_ratio >= 0.99) + 1
    n_modes_95 = np.argmax(energy_ratio >= 0.95) + 1
    print(f"  95%能量所需模态数: {n_modes_95}")
    print(f"  99%能量所需模态数: {n_modes_99}")
    n_modes = min(n_modes_99, 50)
    pod_modes = pod_modes[:, :n_modes]
    pod_coeffs = pod_coeffs[:, :n_modes]
    print(f"  最终使用模态数: {n_modes}")
    print("\n3. 训练高斯过程回归模型...")
    param_mins = np.min(snapshot_params, axis=0)
    param_maxs = np.max(snapshot_params, axis=0)
    normalized_params = (snapshot_params - param_mins) / (param_maxs - param_mins)
    kernel = 1.0 * RBF(length_scale=[1.0, 1.0, 1.0]) + WhiteKernel(noise_level=0.1)
    gp_models = []
    for i in tqdm(range(n_modes), desc="训练GP模型"):
        y = pod_coeffs[:, i]
        gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=42)
        gp_model.fit(normalized_params, y)
        gp_models.append(gp_model)
    print("\n4. 创建ROM模型...")
    rom_model = GaussianProcessROM(n_modes)
    rom_model.gp_models = gp_models
    rom_model.param_mins = param_mins
    rom_model.param_maxs = param_maxs
    rom_model.pod_modes = pod_modes
    print("\n5. 保存模型...")
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    model_path = os.path.join(model_dir, "real_data_rom_model.pkl")
    rom_model.save(model_path)
    model_info = {
        'data_shape': snapshots_matrix.shape,
        'n_modes': n_modes,
        'energy_ratio': energy_ratio[:n_modes],
        'singular_values': singular_values[:n_modes],
        'param_ranges': {
            'power': [param_mins[0], param_maxs[0]],
            'V0': [param_mins[1], param_maxs[1]],
            'time': [param_mins[2], param_maxs[2]]
        }
    }
    info_path = os.path.join(model_dir, "real_data_model_info.pkl")
    joblib.dump(model_info, info_path)
    print(f"模型已保存到: {model_path}")
    print(f"模型信息已保存到: {info_path}")
    print("\n6. 模型验证...")
    test_indices = np.random.choice(len(snapshot_params), min(10, len(snapshot_params)), replace=False)
    total_mse = 0.0
    for idx in test_indices:
        test_params = snapshot_params[idx]
        true_field = snapshots_matrix[:, idx]
        param_dict = {
            'power': test_params[0],
            'V0': test_params[1],
            'time': test_params[2]
        }
        pred_field = rom_model.predict_real_data(param_dict, test_params[2])
        mse = np.mean((pred_field - true_field) ** 2)
        total_mse += mse
        print(f"  测试样本 {idx}: MSE = {mse:.6f}")
    avg_mse = total_mse / len(test_indices)
    print(f"  平均MSE: {avg_mse:.6f}")
    return rom_model, model_info

def predict_with_real_data_model(params_dict, model_path="models/real_data_rom_model.pkl"):
    try:
        rom_model = GaussianProcessROM.load(model_path)
        pred_field = rom_model.predict_real_data(params_dict, params_dict['time'])
        return pred_field
    except Exception as e:
        print(f"预测失败: {e}")
        return None

# ===========================================
# 主流程区
# ===========================================
def optimized_main():
    param_ranges = {
        'viscosity': [0.01, 0.1],
        'velocity': [0.5, 2.0],
        'temperature': [293, 373]
    }
    n_timesteps = 50
    n_points = 40
    n_initial_samples = 20
    n_adaptive_samples = 10
    n_adaptive_iterations = 3
    error_estimator = simple_error_estimator
    sampler = AdaptiveSampler(param_ranges, error_estimator)
    train_params = sampler.initial_samples(n_initial_samples)
    for i in range(n_adaptive_iterations):
        print(f"\n=== 自适应采样迭代 {i+1}/{n_adaptive_iterations} ===")
        snapshot_matrix, snapshot_params = parallel_data_generation(
            train_params, n_timesteps, n_points
        )
        pod_processor = IncrementalPOD(snapshot_matrix.shape[0])
        for j in range(snapshot_matrix.shape[1]):
            pod_processor.add_snapshot(snapshot_matrix[:, j])
        pod_modes, s, n_modes = pod_processor.truncate(0.999)
        pod_coeffs = pod_modes.T @ snapshot_matrix
        rom_model = GaussianProcessROM(n_modes)
        rom_model.pod_modes = pod_modes
        rom_model.fit(snapshot_params, pod_coeffs)
        new_samples = sampler.get_next_samples(n_adaptive_samples)
        train_params.extend(new_samples)
        rom_model.save(f"models/simulated_data_rom_model_iter_{i+1}.pkl")
    dmd_model = train_dmd_enhancement(
        rom_model, train_params, n_timesteps, n_points
    )
    corrector = PhysicsCorrector(n_points)
    final_model = {
        'rom': rom_model,
        'dmd': dmd_model,
        'corrector': corrector
    }
    return final_model

# ===========================================
# main入口
# ===========================================
if __name__ == "__main__":
    print("=== 选择训练模式 ===")
    print("1. 使用模拟数据训练 (原有功能)")
    print("2. 使用实际数据训练 (新功能)")
    choice = input("请选择训练模式 (1 或 2): ").strip()
    if choice == "1":
        print("\n=== 使用模拟数据训练 ===")
        final_model = optimized_main()
        print("\n========== 模型训练后对比日志 ==========")
        model_dir = "models"
        if not os.path.exists(model_dir):
            abs_model_dir = r"D:/ROM/heat_sample/POD_WENTAI/models"
            if os.path.exists(abs_model_dir):
                model_dir = abs_model_dir
                print(f"使用绝对路径模型目录: {model_dir}")
            else:
                os.makedirs(model_dir)
                print(f"已自动创建目录: {model_dir}")
        rom_files = [f for f in os.listdir(model_dir) if f.startswith('simulated_data_rom_model_iter_') and f.endswith('.pkl')]
        rom_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        print(f"共找到 {len(rom_files)} 个模拟数据模型: {rom_files}")
        test_params = {'viscosity': 0.055, 'velocity': 1.6, 'temperature': 320}
        prediction_times = np.linspace(1.0, 50.0, 50)
        n_points = 40
        true_fields = [full_order_model(test_params, t, n_points) for t in prediction_times]
        for fname in rom_files:
            model_path = os.path.join(model_dir, fname)
            print(f"\n--- 模型文件: {fname} ---")
            try:
                data = joblib.load(model_path)
                n_modes = data['n_modes'] if 'n_modes' in data else None
                pod_modes = data['pod_modes'] if 'pod_modes' in data else None
                n_features = pod_modes.shape[0] if pod_modes is not None else None
                print(f"  模态数: {n_modes}")
                print(f"  POD特征维度: {n_features}")
            except Exception as e:
                print(f"  [错误] 读取模型信息失败: {e}")
                continue
            try:
                rom_model = GaussianProcessROM(n_modes)
                rom_model.gp_models = data['gp_models']
                rom_model.param_mins = data['param_mins']
                rom_model.param_maxs = data['param_maxs']
                rom_model.pod_modes = data['pod_modes']
                pred_fields = []
                for t in prediction_times:
                    pred_fields.append(rom_model.predict(test_params, t))
                mse_list = [np.mean((pred - true) ** 2) for pred, true in zip(pred_fields, true_fields)]
                print(f"  平均均方误差: {np.mean(mse_list):.6f}")
                print(f"  1s误差: {mse_list[0]:.6f} | 10s误差: {mse_list[9]:.6f} | 20s误差: {mse_list[19]:.6f} | 50s误差: {mse_list[-1]:.6f}")
            except Exception as e:
                print(f"  [错误] 预测/误差评估失败: {e}")
    elif choice == "2":
        print("\n=== 使用实际数据训练 ===")
        rom_model, model_info = train_with_real_data()
        if rom_model is not None:
            print("\n=== 训练完成 ===")
            print("模型已成功训练并保存")
            print("可以使用 predict_with_real_data_model() 函数进行预测")
            print("\n=== 示例预测 ===")
            test_params = {
                'power': 30000,
                'V0': 0.5,
                'time': 1.0
            }
            pred_result = predict_with_real_data_model(test_params)
            if pred_result is not None:
                print(f"预测结果形状: {pred_result.shape}")
                print(f"预测值范围: [{pred_result.min():.6f}, {pred_result.max():.6f}]")
        else:
            print("训练失败")
    else:
        print("无效选择，程序退出")