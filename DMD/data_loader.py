import numpy as np
import pandas as pd
import h5py
import os
import glob
from scipy.interpolate import griddata
import matplotlib.pyplot as plt

class RealDataLoader:
    """
    真实数据加载器，支持多种数据格式
    """
    
    def __init__(self, data_format='csv', is_3d=False):
        """
        初始化数据加载器
        
        参数:
        - data_format: 数据格式 ('csv', 'hdf5', 'numpy')
        - is_3d: 是否为三维数据
        """
        self.data_format = data_format
        self.is_3d = is_3d  # 新增三维标识
        
    def load_csv_data(self, file_path, spatial_cols=None, time_cols=None, 
                      u_cols=None, v_cols=None, skip_rows=0):
        """
        从CSV文件加载数据
        
        参数:
        - file_path: CSV文件路径
        - spatial_cols: 空间坐标列（可选）
        - time_cols: 时间步列
        - u_cols: u分量列
        - v_cols: v分量列
        - skip_rows: 跳过的行数
        
        返回:
        - snapshots: 快照矩阵
        - spatial_coords: 空间坐标（可选）
        - time_coords: 时间坐标
        """
        print(f"从CSV文件加载数据: {file_path}")
        
        try:
            # 读取CSV文件
            df = pd.read_csv(file_path, skiprows=skip_rows)
            print(f"CSV文件形状: {df.shape}")
            print(f"列名: {list(df.columns)}")
            
            # 如果没有指定列，尝试自动识别
            if time_cols is None:
                # 假设最后一列是时间
                time_cols = [df.columns[-1]]
            
            if u_cols is None or v_cols is None:
                # 尝试自动识别u和v分量
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) >= 2:
                    # 假设前一半是u，后一半是v
                    mid_point = len(numeric_cols) // 2
                    u_cols = numeric_cols[:mid_point]
                    v_cols = numeric_cols[mid_point:]
                else:
                    raise ValueError("无法自动识别u和v分量列")
            
            # 提取数据
            u_data = df[u_cols].values.T  # 转置为 (空间点数, 时间步数)
            v_data = df[v_cols].values.T
            
            # 合并为快照矩阵
            snapshots = np.vstack((u_data, v_data))
            
            # 提取时间坐标
            time_coords = df[time_cols].values.flatten()
            
            # 提取空间坐标（如果有）
            spatial_coords = None
            if spatial_cols is not None:
                spatial_coords = df[spatial_cols].values
            
            print(f"数据加载完成:")
            print(f"  快照矩阵形状: {snapshots.shape}")
            print(f"  时间步数: {len(time_coords)}")
            print(f"  空间点数: {u_data.shape[0]}")
            
            return snapshots, spatial_coords, time_coords
            
        except Exception as e:
            print(f"CSV数据加载失败: {e}")
            return None, None, None
    
    def load_hdf5_data(self, file_path, dataset_name='data'):
        """
        从HDF5文件加载数据
        
        参数:
        - file_path: HDF5文件路径
        - dataset_name: 数据集名称
        
        返回:
        - snapshots: 快照矩阵
        - metadata: 元数据
        """
        print(f"从HDF5文件加载数据: {file_path}")
        
        try:
            with h5py.File(file_path, 'r') as f:
                # 加载主数据集
                data = f[dataset_name][:]
                
                # 加载元数据（如果有）
                metadata = {}
                for key in f.attrs.keys():
                    metadata[key] = f.attrs[key]
                
                # 检查数据格式
                if len(data.shape) == 3:
                    # 假设形状为 (时间步数, 空间点数, 物理量数)
                    nt, nx, nvars = data.shape
                    if nvars == 2:  # u和v分量
                        u_data = data[:, :, 0].T  # 转置为 (空间点数, 时间步数)
                        v_data = data[:, :, 1].T
                        snapshots = np.vstack((u_data, v_data))
                    else:
                        raise ValueError(f"期望2个物理量(u,v)，实际有{nvars}个")
                elif len(data.shape) == 2:
                    # 假设形状为 (空间点数*物理量数, 时间步数)
                    snapshots = data
                else:
                    raise ValueError(f"不支持的数据形状: {data.shape}")
                
                print(f"数据加载完成:")
                print(f"  快照矩阵形状: {snapshots.shape}")
                print(f"  元数据: {metadata}")
                
                return snapshots, metadata
                
        except Exception as e:
            print(f"HDF5数据加载失败: {e}")
            return None, None
    
    def load_numpy_data(self, file_path):
        """
        从NumPy文件加载数据
        
        参数:
        - file_path: .npy或.npz文件路径
        
        返回:
        - snapshots: 快照矩阵
        - metadata: 元数据
        """
        print(f"从NumPy文件加载数据: {file_path}")
        
        try:
            if file_path.endswith('.npz'):
                # 压缩的NumPy文件
                data = np.load(file_path, allow_pickle=True)
                snapshots = data['snapshots'] if 'snapshots' in data else data['data']
                metadata = {key: data[key] for key in data.keys() if key != 'snapshots' and key != 'data'}
            else:
                # 普通的NumPy文件
                snapshots = np.load(file_path, allow_pickle=True)
                metadata = {}
            
            print(f"数据加载完成:")
            print(f"  快照矩阵形状: {snapshots.shape}")
            
            return snapshots, metadata
            
        except Exception as e:
            print(f"NumPy数据加载失败: {e}")
            return None, None
    
    def load_multiple_files(self, file_pattern, data_format='csv', **kwargs):
        """
        加载多个文件并合并
        
        参数:
        - file_pattern: 文件模式（如 'data/*.csv'）
        - data_format: 数据格式
        - **kwargs: 其他参数
        
        返回:
        - snapshots: 合并后的快照矩阵
        - metadata: 元数据
        """
        print(f"加载多个文件: {file_pattern}")
        
        files = glob.glob(file_pattern)
        if not files:
            print(f"未找到匹配的文件: {file_pattern}")
            return None, None
        
        print(f"找到 {len(files)} 个文件")
        
        all_snapshots = []
        all_metadata = []
        
        for file_path in sorted(files):
            print(f"处理文件: {file_path}")
            
            if data_format == 'csv':
                snapshots, spatial_coords, time_coords = self.load_csv_data(file_path, **kwargs)
                if snapshots is not None:
                    all_snapshots.append(snapshots)
                    all_metadata.append({
                        'file': file_path,
                        'spatial_coords': spatial_coords,
                        'time_coords': time_coords
                    })
            elif data_format == 'hdf5':
                snapshots, metadata = self.load_hdf5_data(file_path, **kwargs)
                if snapshots is not None:
                    all_snapshots.append(snapshots)
                    all_metadata.append(metadata)
            elif data_format == 'numpy':
                snapshots, metadata = self.load_numpy_data(file_path)
                if snapshots is not None:
                    all_snapshots.append(snapshots)
                    all_metadata.append(metadata)
        
        if not all_snapshots:
            print("没有成功加载任何文件")
            return None, None
        
        # 合并所有快照
        if len(all_snapshots) == 1:
            snapshots = all_snapshots[0]
        else:
            # 水平合并（增加时间步数）
            snapshots = np.hstack(all_snapshots)
        
        print(f"合并完成:")
        print(f"  最终快照矩阵形状: {snapshots.shape}")
        print(f"  文件数: {len(all_snapshots)}")
        
        return snapshots, all_metadata
    
    def validate_data(self, snapshots):
        """
        验证数据格式
        
        参数:
        - snapshots: 快照矩阵
        
        返回:
        - is_valid: 是否有效
        - message: 验证消息
        """
        if snapshots is None:
            return False, "数据为空"
        
        if not isinstance(snapshots, np.ndarray):
            return False, "数据不是numpy数组"
        
        if self.is_3d:
            # 三维数据验证
            if snapshots.ndim != 2:
                return False, f"三维数据应为2维矩阵，实际维度: {snapshots.ndim}"
            return True, "三维数据验证通过"
        else:
            # 二维数据验证（保持原逻辑）
            if len(snapshots.shape) != 2:
                return False, f"数据维度错误，期望2维，实际{len(snapshots.shape)}维"
            
            if snapshots.shape[0] % 2 != 0:
                return False, "空间维度必须是偶数（u和v分量）"
            
            # 检查数值有效性
            if np.any(np.isnan(snapshots)):
                return False, "数据包含NaN值"
            
            if np.any(np.isinf(snapshots)):
                return False, "数据包含无穷大值"
            
            return True, "数据格式有效"
    
    def preprocess_data(self, snapshots, normalize=True, remove_mean=True):
        """
        数据预处理
        
        参数:
        - snapshots: 原始快照矩阵
        - normalize: 是否归一化
        - remove_mean: 是否去除均值
        
        返回:
        - processed_snapshots: 预处理后的快照矩阵
        - preprocessing_info: 预处理信息
        """
        print("开始数据预处理...")
        
        processed_snapshots = snapshots.copy()
        preprocessing_info = {}
        
        # 去除均值
        if remove_mean:
            mean_field = np.mean(processed_snapshots, axis=1, keepdims=True)
            processed_snapshots = processed_snapshots - mean_field
            preprocessing_info['mean_field'] = mean_field
            print(f"已去除均值，均值范围: [{mean_field.min():.6f}, {mean_field.max():.6f}]")
        
        # 归一化
        if normalize:
            data_min = np.min(processed_snapshots)
            data_max = np.max(processed_snapshots)
            if data_max > data_min:
                processed_snapshots = (processed_snapshots - data_min) / (data_max - data_min)
                preprocessing_info['normalization'] = {
                    'min': data_min,
                    'max': data_max
                }
                print(f"已归一化到[0,1]范围")
        
        print("数据预处理完成")
        return processed_snapshots, preprocessing_info
    
    def create_sample_data(self, nx=80, ny=60, nt=100, dt=0.1):
        """
        创建示例数据（用于测试）
        
        参数:
        - nx, ny: 空间网格尺寸
        - nt: 时间步数
        - dt: 时间步长
        
        返回:
        - snapshots: 示例快照矩阵
        - metadata: 元数据
        """
        print("创建示例数据...")
        
        # 创建空间网格
        x = np.linspace(0, 100, nx)
        y = np.linspace(0, 60, ny)
        X, Y = np.meshgrid(x, y)
        
        # 创建时间序列
        t = np.arange(0, nt * dt, dt)
        
        # 生成示例流场数据
        u_snapshots = np.zeros((nx*ny, nt))
        v_snapshots = np.zeros((nx*ny, nt))
        
        for i, time in enumerate(t):
            # 简单的涡流模式
            u_field = np.sin(2*np.pi*X/50 + time) * np.cos(2*np.pi*Y/30)
            v_field = -np.cos(2*np.pi*X/50 + time) * np.sin(2*np.pi*Y/30)
            
            u_snapshots[:, i] = u_field.flatten()
            v_snapshots[:, i] = v_field.flatten()
        
        snapshots = np.vstack((u_snapshots, v_snapshots))
        
        metadata = {
            'nx': nx,
            'ny': ny,
            'nt': nt,
            'dt': dt,
            'x_range': [x.min(), x.max()],
            'y_range': [y.min(), y.max()],
            't_range': [t.min(), t.max()]
        }
        
        print(f"示例数据创建完成:")
        print(f"  快照矩阵形状: {snapshots.shape}")
        print(f"  空间网格: {nx} x {ny}")
        print(f"  时间步数: {nt}")
        
        return snapshots, metadata

def demo_data_loading():
    """演示数据加载功能"""
    loader = RealDataLoader()
    
    print("=== 数据加载器演示 ===")
    
    # 1. 创建示例数据
    print("\n1. 创建示例数据...")
    snapshots, metadata = loader.create_sample_data()
    
    # 2. 验证数据
    print("\n2. 验证数据...")
    is_valid, message = loader.validate_data(snapshots)
    print(f"数据验证结果: {message}")
    
    # 3. 预处理数据
    print("\n3. 预处理数据...")
    processed_snapshots, preprocessing_info = loader.preprocess_data(snapshots)
    
    # 4. 保存示例数据
    print("\n4. 保存示例数据...")
    os.makedirs('sample_data', exist_ok=True)
    
    # 保存为CSV格式
    df = pd.DataFrame(processed_snapshots.T)
    df.to_csv('sample_data/sample_data.csv', index=False)
    print("示例数据已保存为: sample_data/sample_data.csv")
    
    # 保存为NumPy格式
    np.savez('sample_data/sample_data.npz', 
             snapshots=processed_snapshots,
             metadata=metadata,
             preprocessing_info=preprocessing_info)
    print("示例数据已保存为: sample_data/sample_data.npz")
    
    print("\n数据加载器演示完成!")

if __name__ == '__main__':
    demo_data_loading() 