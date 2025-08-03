#!/usr/bin/env python3
"""
真实数据DMD分析示例

本脚本演示如何使用真实数据进行DMD分析,包括数据准备、加载、分析和结果可视化。
"""

import numpy as np
import pandas as pd
import os
import sys
from data_loader import RealDataLoader

def create_example_csv_data():
    """创建示例CSV数据"""
    print("创建示例CSV数据...")
    
    # 创建空间网格
    nx, ny = 20, 15  # 较小的网格用于演示
    x = np.linspace(0, 10, nx)
    y = np.linspace(0, 8, ny)
    
    # 创建时间序列
    nt = 50
    t = np.linspace(0, 5, nt)
    
    # 生成示例流场数据
    data_rows = []
    for i in range(nx):
        for j in range(ny):
            row = {'x': x[i], 'y': y[j]}
            
            # 生成u和v分量
            for k, time in enumerate(t):
                # 简单的涡流模式
                u_val = np.sin(2*np.pi*x[i]/5 + time) * np.cos(2*np.pi*y[j]/4)
                v_val = -np.cos(2*np.pi*x[i]/5 + time) * np.sin(2*np.pi*y[j]/4)
                
                row[f'u{k+1}'] = u_val
                row[f'v{k+1}'] = v_val
            
            data_rows.append(row)
    
    # 创建DataFrame
    df = pd.DataFrame(data_rows)
    
    # 保存为CSV
    os.makedirs('example_data', exist_ok=True)
    csv_path = 'example_data/flow_data.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"示例CSV数据已保存: {csv_path}")
    print(f"数据形状: {df.shape}")
    print(f"列数: {len(df.columns)}")
    
    return csv_path

def create_example_hdf5_data():
    """创建示例HDF5数据"""
    print("创建示例HDF5数据...")
    
    try:
        import h5py
        
        # 创建数据
        nx, ny, nt = 20, 15, 50
        data = np.zeros((nt, nx*ny, 2))
        
        # 生成示例流场
        x = np.linspace(0, 10, nx)
        y = np.linspace(0, 8, ny)
        t = np.linspace(0, 5, nt)
        
        for k, time in enumerate(t):
            for i in range(nx):
                for j in range(ny):
                    idx = i * ny + j
                    # u分量
                    data[k, idx, 0] = np.sin(2*np.pi*x[i]/5 + time) * np.cos(2*np.pi*y[j]/4)
                    # v分量
                    data[k, idx, 1] = -np.cos(2*np.pi*x[i]/5 + time) * np.sin(2*np.pi*y[j]/4)
        
        # 保存为HDF5
        os.makedirs('example_data', exist_ok=True)
        h5_path = 'example_data/flow_data.h5'
        
        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('data', data=data)
            f.attrs['nx'] = nx
            f.attrs['ny'] = ny
            f.attrs['nt'] = nt
            f.attrs['dt'] = 0.1
        
        print(f"示例HDF5数据已保存: {h5_path}")
        print(f"数据形状: {data.shape}")
        
        return h5_path
        
    except ImportError:
        print("h5py未安装，跳过HDF5示例")
        return None

def create_example_numpy_data():
    """创建示例NumPy数据"""
    print("创建示例NumPy数据...")
    
    # 创建数据
    nx, ny, nt = 20, 15, 50
    u_data = np.zeros((nx*ny, nt))
    v_data = np.zeros((nx*ny, nt))
    
    # 生成示例流场
    x = np.linspace(0, 10, nx)
    y = np.linspace(0, 8, ny)
    t = np.linspace(0, 5, nt)
    
    for k, time in enumerate(t):
        for i in range(nx):
            for j in range(ny):
                idx = i * ny + j
                # u分量
                u_data[idx, k] = np.sin(2*np.pi*x[i]/5 + time) * np.cos(2*np.pi*y[j]/4)
                # v分量
                v_data[idx, k] = -np.cos(2*np.pi*x[i]/5 + time) * np.sin(2*np.pi*y[j]/4)
    
    # 合并为快照矩阵
    snapshots = np.vstack((u_data, v_data))
    
    # 保存为NumPy文件
    os.makedirs('example_data', exist_ok=True)
    npz_path = 'example_data/flow_data.npz'
    
    np.savez(npz_path,
             snapshots=snapshots,
             nx=nx, ny=ny, nt=nt, dt=0.1,
             x_range=[x.min(), x.max()],
             y_range=[y.min(), y.max()],
             t_range=[t.min(), t.max()])
    
    print(f"示例NumPy数据已保存: {npz_path}")
    print(f"快照矩阵形状: {snapshots.shape}")
    
    return npz_path

def demo_data_loading():
    """演示数据加载功能"""
    print("=== 数据加载演示 ===")
    
    loader = RealDataLoader()
    
    # 1. 创建示例数据
    print("\n1. 创建示例数据...")
    csv_path = create_example_csv_data()
    h5_path = create_example_hdf5_data()
    npz_path = create_example_numpy_data()
    
    # 2. 测试CSV数据加载
    print("\n2. 测试CSV数据加载...")
    if csv_path and os.path.exists(csv_path):
        snapshots, spatial_coords, time_coords = loader.load_csv_data(csv_path)
        if snapshots is not None:
            is_valid, message = loader.validate_data(snapshots)
            print(f"CSV数据验证: {message}")
            if is_valid:
                processed_snapshots, preprocessing_info = loader.preprocess_data(snapshots)
                print(f"CSV数据预处理完成，形状: {processed_snapshots.shape}")
    
    # 3. 测试HDF5数据加载
    print("\n3. 测试HDF5数据加载...")
    if h5_path and os.path.exists(h5_path):
        snapshots, metadata = loader.load_hdf5_data(h5_path)
        if snapshots is not None:
            is_valid, message = loader.validate_data(snapshots)
            print(f"HDF5数据验证: {message}")
            if is_valid:
                processed_snapshots, preprocessing_info = loader.preprocess_data(snapshots)
                print(f"HDF5数据预处理完成，形状: {processed_snapshots.shape}")
    
    # 4. 测试NumPy数据加载
    print("\n4. 测试NumPy数据加载...")
    if npz_path and os.path.exists(npz_path):
        snapshots, metadata = loader.load_numpy_data(npz_path)
        if snapshots is not None:
            is_valid, message = loader.validate_data(snapshots)
            print(f"NumPy数据验证: {message}")
            if is_valid:
                processed_snapshots, preprocessing_info = loader.preprocess_data(snapshots)
                print(f"NumPy数据预处理完成，形状: {processed_snapshots.shape}")
    
    print("\n数据加载演示完成!")

def demo_dmd_analysis():
    """演示DMD分析"""
    print("\n=== DMD分析演示 ===")
    
    # 使用NumPy数据进行分析
    npz_path = 'example_data/flow_data.npz'
    if os.path.exists(npz_path):
        print(f"使用数据文件: {npz_path}")
        
        # 运行DMD分析
        cmd = f"python demo.py --real-data {npz_path} --format numpy --adaptive --dt 0.1"
        print(f"执行命令: {cmd}")
        
        # 这里可以实际执行命令，但为了演示，我们只打印命令
        print("请手动执行上述命令进行DMD分析")
        
    else:
        print("示例数据文件不存在，请先运行数据创建")

def main():
    """主函数"""
    print("真实数据DMD分析示例")
    print("=" * 50)
    
    # 1. 数据加载演示
    demo_data_loading()
    
    # 2. DMD分析演示
    demo_dmd_analysis()
    
    print("\n" + "=" * 50)
    print("示例完成!")
    print("\n使用说明:")
    print("1. 运行 'python example_real_data.py' 创建示例数据")
    print("2. 运行 'python demo.py --real-data example_data/flow_data.npz --format numpy --adaptive' 进行DMD分析")
    print("3. 查看 result/ 目录中的结果文件")

if __name__ == '__main__':
    main() 