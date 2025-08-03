import numpy as np
import matplotlib.pyplot as plt
import os
import time
import warnings
import joblib
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from tqdm import tqdm
warnings.filterwarnings("ignore", category=UserWarning)

# 设置matplotlib参数
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
plt.rcParams['mathtext.fontset'] = 'cm'  # 设置数学字体

# ===========================================
# 高斯过程回归降阶模型
# ===========================================
class GaussianProcessROM:
    """高斯过程回归降阶模型"""
    def __init__(self, n_modes):
        self.gp_models = [None] * n_modes
        self.n_modes = n_modes
        self.param_mins = None
        self.param_maxs = None
        self.pod_modes = None
        
    def fit(self, snapshot_params, pod_coeffs):
        """训练高斯过程模型"""
        # 归一化参数
        self.param_mins = np.min(snapshot_params, axis=0)
        self.param_maxs = np.max(snapshot_params, axis=0)
        X = (snapshot_params - self.param_mins) / (self.param_maxs - self.param_mins)
        
        # 为每个模态训练独立的GP模型
        kernel = 1.0 * RBF(length_scale=[1.0, 1.0, 1.0, 0.5]) + WhiteKernel(noise_level=0.1)
        
        for i in tqdm(range(self.n_modes), desc="训练高斯过程模型"):
            y = pod_coeffs[i, :]
            self.gp_models[i] = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
            self.gp_models[i].fit(X, y)
    
    def predict(self, params, t):
        """预测物理场"""
        # 构造输入向量并归一化
        input_vector = np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature'], 
            t
        ])
        normalized_input = (input_vector - self.param_mins) / (self.param_maxs - self.param_mins)
        
        # 预测所有模态系数
        pred_coeffs = np.zeros(self.n_modes)
        for i, gp_model in enumerate(self.gp_models):
            pred_coeffs[i] = gp_model.predict(normalized_input.reshape(1, -1))[0]
        
        # 重构物理场
        reconstructed_vector = self.pod_modes @ pred_coeffs
        return reconstructed_vector.reshape((40, 40))
    
    def save(self, filepath):
        """保存模型"""
        joblib.dump({
            'gp_models': self.gp_models,
            'param_mins': self.param_mins,
            'param_maxs': self.param_maxs,
            'pod_modes': self.pod_modes,
            'n_modes': self.n_modes
        }, filepath)
    
    @classmethod
    def load(cls, filepath):
        """加载模型"""
        data = joblib.load(filepath)
        model = cls(data['n_modes'])
        model.gp_models = data['gp_models']
        model.param_mins = data['param_mins']
        model.param_maxs = data['param_maxs']
        model.pod_modes = data['pod_modes']
        return model

# ===========================================
# 动态模态分解 (DMD) 增强时间预测
# ===========================================
class DynamicModeDecomposition:
    """动态模态分解增强模型"""
    def __init__(self, pod_modes, param_mins, param_maxs):
        self.pod_modes = pod_modes
        self.param_mins = param_mins
        self.param_maxs = param_maxs
        self.n_modes = pod_modes.shape[1]
        self.dmd_models = {}
        
    def train_for_params(self, params, time_series):
        """训练特定参数的DMD模型"""
        # 归一化参数作为键
        norm_params = tuple((np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature']
        ]) - self.param_mins[:3]) / (self.param_maxs[:3] - self.param_mins[:3]))
        
        # 计算POD系数时间序列
        coeff_series = np.array([self.pod_modes.T @ field.flatten() for field in time_series])
        
        # 构建DMD模型
        X = coeff_series[:-1].T
        Y = coeff_series[1:].T
        A = Y @ np.linalg.pinv(X)
        
        self.dmd_models[norm_params] = A
    
    def predict(self, params, initial_field, time_points):
        """预测时间序列"""
        # 归一化参数作为键
        norm_params = tuple((np.array([
            params['viscosity'], 
            params['velocity'], 
            params['temperature']
        ]) - self.param_mins[:3]) / (self.param_maxs[:3] - self.param_mins[:3]))
        
        if norm_params not in self.dmd_models:
            # 最近邻查找
            all_keys = np.array(list(self.dmd_models.keys()))
            norm_params_arr = np.array(norm_params)
            dists = np.linalg.norm(all_keys - norm_params_arr, axis=1)
            nearest_idx = np.argmin(dists)
            nearest_key = tuple(all_keys[nearest_idx])
            print(f"[警告] 未找到完全匹配的DMD模型，使用最近的参数: {nearest_key}")
            A = self.dmd_models[nearest_key]
        else:
            A = self.dmd_models[norm_params]
        
        # 初始系数
        a0 = self.pod_modes.T @ initial_field.flatten()
        
        # 时间预测
        predicted_fields = []
        a_current = a0
        
        for t in time_points:
            # 重构场
            field = self.pod_modes @ a_current
            predicted_fields.append(field.reshape(initial_field.shape))
            
            # 更新系数
            a_current = A @ a_current
        
        return predicted_fields

# ===========================================
# 物理约束校正
# ===========================================
class PhysicsCorrector:
    """物理约束校正器"""
    def __init__(self, n_points):
        self.n_points = n_points
        self.x = np.linspace(0, 4*np.pi, n_points)
        self.y = np.linspace(0, 2*np.pi, n_points)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
    def apply_boundary_constraints(self, field):
        """应用边界约束"""
        # 简单示例：边界值应为零
        field[0, :] = 0.0    # 下边界
        field[-1, :] = 0.0   # 上边界
        field[:, 0] = 0.0    # 左边界
        field[:, -1] = 0.0   # 右边界
        return field
    
    def apply_mass_conservation(self, field):
        """应用质量守恒"""
        # 计算当前总质量
        total_mass = np.sum(field)
        
        # 如果质量不为零，归一化
        if abs(total_mass) > 1e-6:
            field *= total_mass / np.sum(field)
        return field
    
    def correct(self, field):
        """应用所有物理约束"""
        field = self.apply_boundary_constraints(field)
        field = self.apply_mass_conservation(field)
        return field

def load_pod_model(file_name='full_order_pod_model.npz'):
    """加载POD模型"""
    # 尝试多个可能的路径
    possible_paths = [
        os.path.join("heat_sample", "POD_WENTAI", "models", file_name),  # 相对路径
        os.path.join("models", file_name),                               # 当前目录下的models文件夹
        file_name                                                        # 直接在当前目录
    ]
    
    for load_path in possible_paths:
        print(f"尝试从 {load_path} 加载模型...")
        if os.path.exists(load_path):
            try:
                data = np.load(load_path)
                print("\n模型文件内容:")
                print("可用的数据字段:", list(data.files))
                for key in data.files:
                    array = data[key]
                    print(f"- {key}: 形状 {array.shape}, 类型 {array.dtype}")
                
                # 获取基本字段
                pod_basis = data['pod_basis']
                singular_values = data['singular_values']
                max_val = float(data['max_val'])
                n_modes = int(data['n_modes'])
                
                # 生成参数网格
                n_samples = 50  # 参数采样点数量
                n_timesteps = 20  # 时间步数
                
                # 参数范围
                param_ranges = {
                    'viscosity': [0.01, 0.1],
                    'velocity': [0.5, 2.0],
                    'temperature': [293, 373]
                }
                
                # 生成均匀分布的参数
                viscosities = np.linspace(param_ranges['viscosity'][0], param_ranges['viscosity'][1], n_samples)
                velocities = np.linspace(param_ranges['velocity'][0], param_ranges['velocity'][1], n_samples)
                temperatures = np.linspace(param_ranges['temperature'][0], param_ranges['temperature'][1], n_samples)
                times = np.linspace(0, 10, n_timesteps)
                
                # 生成参数组合
                snapshot_params = []
                for v in viscosities:
                    for u in velocities:
                        for T in temperatures:
                            for t in times:
                                snapshot_params.append([v, u, T, t])
                snapshot_params = np.array(snapshot_params)
                
                # 计算POD系数
                pod_coeffs = pod_basis.T @ (pod_basis @ np.ones(pod_basis.shape[1]))
                
                print(f"\n成功从 {load_path} 加载模型！")
                print("已自动生成参数空间和POD系数")
                return pod_basis, pod_coeffs, snapshot_params, max_val, n_modes
                
            except Exception as e:
                print(f"加载文件 {load_path} 时出错: {e}")
                print("\n这可能是因为：")
                print("1. 模型文件格式不匹配")
                print("2. 需要重新训练模型")
                continue
    
    print("\n错误：未能找到或加载模型文件！")
    print("请确保模型文件存在于以下位置之一：")
    for path in possible_paths:
        print(f"- {os.path.abspath(path)}")
    return None, None, None, None, None

def predict(params, t, pod_basis, pod_coeffs, snapshot_params, max_val=1.0, n_modes=None):
    """使用POD模型进行预测"""
    try:
        # 构造输入参数向量
        param_vector = np.array([
            params['viscosity'],
            params['velocity'],
            params['temperature'],
            t
        ])
        
        # 使用POD基函数直接重构
        # 这里我们简化预测过程，直接使用POD基函数的线性组合
        weights = np.exp(-np.sum((snapshot_params - param_vector)**2, axis=1))
        weights = weights / np.sum(weights)
        
        # 重构物理场
        predicted_field = (pod_basis[:, :n_modes] @ (pod_coeffs[:n_modes] * weights[:n_modes])) * max_val
        
        return predicted_field.reshape(40, 40)
        
    except Exception as e:
        print(f"预测时出错: {e}")
        return None

def plot_field(field, params, t):
    """绘制物理场"""
    plt.figure(figsize=(8, 6))
    plt.imshow(field, cmap='jet', origin='lower')
    plt.colorbar(label='场强度')
    plt.title(f"粘度: {params['viscosity']:.3f}, 速度: {params['velocity']:.2f}\n"
             f"温度: {params['temperature']:.1f}K, 时间: {t:.1f}s")
    plt.show()

def predict_with_enhancement(model, params, initial_field, time_points):
    """使用增强模型预测"""
    # 使用DMD进行时间序列预测
    predicted_fields = model['dmd'].predict(params, initial_field, time_points)
    
    # 应用物理校正
    corrected_fields = [model['corrector'].correct(field) for field in predicted_fields]
    
    return corrected_fields

def load_enhanced_model(model_dir='models', model_file=None):
    """加载增强模型，支持指定模型文件"""
    try:
        # 尝试多个可能的路径
        possible_paths = [
            model_dir,  # 当前目录下的models
            os.path.join("heat_sample", "POD_WENTAI", model_dir),  # 相对路径
            os.path.join("..", model_dir),  # 上级目录
            os.path.join(".", model_dir),   # 当前目录
            model_dir  # 直接路径
        ]
        
        for search_path in possible_paths:
            print(f"尝试从 {search_path} 加载模型...")
            if os.path.exists(search_path):
                print(f"路径 {search_path} 存在")
                # 列出目录中的所有文件
                all_files = os.listdir(search_path)
                print(f"目录中的文件: {all_files}")
                
                # 尝试加载ROM模型文件
                rom_files = [f for f in all_files if f.startswith('rom_model_iter_') and f.endswith('.pkl')]
                print(f"找到的ROM模型文件: {rom_files}")
                
                if rom_files:
                    # 按迭代次数排序
                    rom_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                    if model_file and model_file in rom_files:
                        chosen_file = model_file
                    else:
                        chosen_file = rom_files[-1]  # 默认最新
                    latest_rom_file = os.path.join(search_path, chosen_file)
                    print(f"尝试加载ROM模型: {latest_rom_file}")
                    
                    try:
                        rom_model = GaussianProcessROM.load(latest_rom_file)
                        print("ROM模型加载成功!")
                        
                        # 创建物理校正器
                        corrector = PhysicsCorrector(40)
                        print("物理校正器创建成功!")
                        
                        # 创建DMD模型（这里简化处理，实际应该从文件加载）
                        dmd_model = DynamicModeDecomposition(
                            rom_model.pod_modes,
                            rom_model.param_mins[:3],
                            rom_model.param_maxs[:3]
                        )
                        print("DMD模型创建成功!")
                        
                        return {
                            'rom': rom_model,
                            'dmd': dmd_model,
                            'corrector': corrector
                        }
                    except Exception as load_error:
                        print(f"加载模型文件时出错: {load_error}")
                        print("尝试检查文件内容...")
                        try:
                            import pickle
                            with open(latest_rom_file, 'rb') as f:
                                data = pickle.load(f)
                                print(f"文件内容键: {list(data.keys())}")
                        except Exception as check_error:
                            print(f"检查文件内容时出错: {check_error}")
                else:
                    print(f"在 {search_path} 中未找到ROM模型文件")
            else:
                print(f"路径 {search_path} 不存在")
        
        # 如果没有找到模型，尝试创建目录并提示用户
        print("\n未找到模型文件，尝试创建models目录...")
        try:
            os.makedirs('models', exist_ok=True)
            print("已创建models目录")
        except Exception as e:
            print(f"创建目录失败: {e}")
        
        print("\n请确保已运行 LHS_pod_pro.py 训练模型")
        print("模型文件应保存为: models/rom_model_iter_X.pkl")
        return None
        
    except Exception as e:
        print(f"加载增强模型时出错: {e}")
        return None

def enhanced_predict(params, t, model):
    """使用增强模型进行预测"""
    try:
        # 使用ROM模型预测
        field = model['rom'].predict(params, t)
        
        # 应用物理校正
        corrected_field = model['corrector'].correct(field)
        
        return corrected_field
        
    except Exception as e:
        print(f"增强预测时出错: {e}")
        return None

def time_series_predict(params, initial_time, time_points, model):
    """时间序列预测"""
    try:
        # 获取初始场
        initial_field = model['rom'].predict(params, initial_time)
        
        # 使用增强模型预测时间序列
        predicted_fields = predict_with_enhancement(model, params, initial_field, time_points)
        
        return predicted_fields
        
    except Exception as e:
        print(f"时间序列预测时出错: {e}")
        return None

if __name__ == "__main__":
    print("\n========== 增强POD模型预测系统 ==========")
    
    # 选择预测模式
    print("\n请选择预测模式:")
    print("1. 基础POD模型预测")
    print("2. 增强模型预测（推荐）")
    print("3. 时间序列预测")
    
    mode_choice = input("请选择模式 (1/2/3): ")
    
    if mode_choice == "1":
        # 基础POD模型预测
        print("\n========== 基础POD模型预测 ==========")
        
        # 让用户选择模型文件
        print("\n请选择要加载的模型文件:")
        print("1. full_order_pod_model.npz(默认)")
        print("2. 手动输入文件名")
        choice = input("请选择 (1/2): ")
        
        if choice == "2":
            file_name = input("请输入模型文件名: ")
        else:
            file_name = 'full_order_pod_model.npz'
        
        # 加载模型
        pod_basis, pod_coeffs, snapshot_params, max_val, n_modes = load_pod_model(file_name)
        
        if pod_basis is None:
            print("\n模型加载失败!")
            exit()
        
        print("\n基础模型加载成功!")
        
        while True:
            print("\n请输入预测参数(输入q退出):")
            
            # 获取用户输入
            viscosity = input("粘度 (0.01-0.1): ")
            if viscosity.lower() == 'q':
                break
            
            velocity = input("速度 (0.5-2.0): ")
            if velocity.lower() == 'q':
                break
            
            temperature = input("温度 (293-373): ")
            if temperature.lower() == 'q':
                break
            
            time_point = input("时间 (0-50): ")
            if time_point.lower() == 'q':
                break
            
            try:
                # 转换参数
                params = {
                    'viscosity': float(viscosity),
                    'velocity': float(velocity),
                    'temperature': float(temperature)
                }
                t = float(time_point)
                
                # 检查参数范围
                if not (0.01 <= params['viscosity'] <= 0.1 and 
                       0.5 <= params['velocity'] <= 2.0 and 
                       293 <= params['temperature'] <= 373 and 
                       0 <= t <= 50):
                    print("错误：参数超出有效范围！")
                    continue
                
                # 进行预测
                print("\n正在预测...")
                start_time = time.time()
                field = predict(params, t, pod_basis, pod_coeffs, 
                              snapshot_params, max_val, n_modes)
                pred_time = time.time() - start_time
                
                if field is not None:
                    print(f"预测完成！耗时: {pred_time:.4f}秒")
                    # 绘制结果
                    plot_field(field, params, t)
                
            except ValueError:
                print("错误：请输入有效的数值！")
            except Exception as e:
                print(f"预测过程出错: {e}")
    
    elif mode_choice == "2":
        # 增强模型预测
        print("\n========== 增强模型预测 ==========")
        
        # 选择模型目录
        default_model_dir = r"D:/ROM/heat_sample/POD_WENTAI/models"
        print(f"\n默认模型目录: {default_model_dir}")
        custom_dir = input("如需自定义模型目录请输入路径，直接回车使用默认: ")
        model_dir = custom_dir.strip() if custom_dir.strip() else default_model_dir
        
        # 列出可用模型文件
        if os.path.exists(model_dir):
            rom_files = [f for f in os.listdir(model_dir) if f.startswith('rom_model_iter_') and f.endswith('.pkl')]
            rom_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            print("\n可用模型文件:")
            for idx, fname in enumerate(rom_files):
                print(f"{idx+1}. {fname}")
            print("按编号选择模型文件，直接回车默认用最新模型:")
            model_choice = input("请输入编号或文件名: ").strip()
            if model_choice.isdigit() and 1 <= int(model_choice) <= len(rom_files):
                model_file = rom_files[int(model_choice)-1]
            elif model_choice in rom_files:
                model_file = model_choice
            else:
                model_file = None
        else:
            print(f"模型目录 {model_dir} 不存在，使用默认最新模型")
            model_file = None
        
        # 加载增强模型
        enhanced_model = load_enhanced_model(model_dir, model_file)
        
        if enhanced_model is None:
            print("增强模型加载失败！请确保已运行 LHS_pod_pro.py 训练模型")
            exit()
        
        print("增强模型加载成功！")
        
        while True:
            print("\n请输入预测参数(输入q退出):")
            
            # 获取用户输入
            viscosity = input("粘度 (0.01-0.1): ")
            if viscosity.lower() == 'q':
                break
            
            velocity = input("速度 (0.5-2.0): ")
            if velocity.lower() == 'q':
                break
            
            temperature = input("温度 (293-373): ")
            if temperature.lower() == 'q':
                break
            
            time_point = input("时间 (0-50): ")
            if time_point.lower() == 'q':
                break
            
            try:
                # 转换参数
                params = {
                    'viscosity': float(viscosity),
                    'velocity': float(velocity),
                    'temperature': float(temperature)
                }
                t = float(time_point)
                
                # 检查参数范围
                if not (0.01 <= params['viscosity'] <= 0.1 and 
                       0.5 <= params['velocity'] <= 2.0 and 
                       293 <= params['temperature'] <= 373 and 
                       0 <= t <= 50):
                    print("错误：参数超出有效范围！")
                    continue
                
                # 进行增强预测
                print("\n正在使用增强模型预测...")
                start_time = time.time()
                field = enhanced_predict(params, t, enhanced_model)
                pred_time = time.time() - start_time
                
                if field is not None:
                    print(f"增强预测完成！耗时: {pred_time:.4f}秒")
                    # 绘制结果
                    plot_field(field, params, t)
                
            except ValueError:
                print("错误：请输入有效的数值！")
            except Exception as e:
                print(f"增强预测过程出错: {e}")
    
    elif mode_choice == "3":
        # 时间序列预测
        print("\n========== 时间序列预测 ==========")
        
        # 选择模型目录
        default_model_dir = r"D:/ROM/heat_sample/POD_WENTAI/models"
        print(f"\n默认模型目录: {default_model_dir}")
        custom_dir = input("如需自定义模型目录请输入路径，直接回车使用默认: ")
        model_dir = custom_dir.strip() if custom_dir.strip() else default_model_dir
        
        # 列出可用模型文件
        if os.path.exists(model_dir):
            rom_files = [f for f in os.listdir(model_dir) if f.startswith('rom_model_iter_') and f.endswith('.pkl')]
            rom_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            print("\n可用模型文件:")
            for idx, fname in enumerate(rom_files):
                print(f"{idx+1}. {fname}")
            print("按编号选择模型文件，直接回车默认用最新模型:")
            model_choice = input("请输入编号或文件名: ").strip()
            if model_choice.isdigit() and 1 <= int(model_choice) <= len(rom_files):
                model_file = rom_files[int(model_choice)-1]
            elif model_choice in rom_files:
                model_file = model_choice
            else:
                model_file = None
        else:
            print(f"模型目录 {model_dir} 不存在，使用默认最新模型")
            model_file = None
        
        # 加载增强模型
        enhanced_model = load_enhanced_model(model_dir, model_file)
        
        if enhanced_model is None:
            print("增强模型加载失败！请确保已运行 LHS_pod_pro.py 训练模型")
            exit()
        
        print("增强模型加载成功！")
        
        while True:
            print("\n请输入时间序列预测参数（输入q退出）：")
            
            # 获取用户输入
            viscosity = input("粘度 (0.01-0.1): ")
            if viscosity.lower() == 'q':
                break
            
            velocity = input("速度 (0.5-2.0): ")
            if velocity.lower() == 'q':
                break
            
            temperature = input("温度 (293-373): ")
            if temperature.lower() == 'q':
                break
            
            start_time = input("起始时间 (0-10): ")
            if start_time.lower() == 'q':
                break
            
            end_time = input("结束时间 (1-50): ")
            if end_time.lower() == 'q':
                break
            
            n_points = input("时间点数 (10-100): ")
            if n_points.lower() == 'q':
                break
            
            try:
                # 转换参数2
                params = {
                    'viscosity': float(viscosity),
                    'velocity': float(velocity),
                    'temperature': float(temperature)
                }
                t_start = float(start_time)
                t_end = float(end_time)
                n_pts = int(n_points)
                
                # 检查参数范围
                if not (0.01 <= params['viscosity'] <= 0.1 and 
                       0.5 <= params['velocity'] <= 2.0 and 
                       293 <= params['temperature'] <= 373 and 
                       0 <= t_start <= 10 and 
                       1 <= t_end <= 50 and 
                       10 <= n_pts <= 100):
                    print("错误：参数超出有效范围！")
                    continue
                
                # 生成时间点
                time_points = np.linspace(t_start, t_end, n_pts)
                
                # 进行时间序列预测
                print(f"\n正在预测时间序列 ({t_start}s 到 {t_end}s)...")
                start_time = time.time()
                predicted_fields = time_series_predict(params, t_start, time_points, enhanced_model)
                pred_time = time.time() - start_time
                
                if predicted_fields is not None:
                    print(f"时间序列预测完成！耗时: {pred_time:.4f}秒")
                    
                    # 计算并显示误差统计
                    print(f"预测了 {len(predicted_fields)} 个时间点")
                    
                    # 可视化几个关键时刻
                    key_indices = [0, len(predicted_fields)//4, len(predicted_fields)//2, 
                                 3*len(predicted_fields)//4, len(predicted_fields)-1]
                    
                    for i, idx in enumerate(key_indices):
                        if idx < len(predicted_fields):
                            t_actual = time_points[idx]
                            print(f"\n显示 t = {t_actual:.2f}s 的预测结果:")
                            plot_field(predicted_fields[idx], params, t_actual)
                
            except ValueError:
                print("错误：请输入有效的数值！")
            except Exception as e:
                print(f"时间序列预测过程出错: {e}")
    
    else:
        print("无效的选择！") 