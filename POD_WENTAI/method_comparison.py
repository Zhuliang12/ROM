#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.interpolate import Rbf
import sys
import os

# 导入两种方法
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import LHS_pod_pro
import LHS_pod

class MethodComparison:
    """方法对比分析器"""
    
    def __init__(self):
        self.test_params = {
            'viscosity': 0.055,
            'velocity': 1.6,
            'temperature': 320
        }
        self.test_time = 5.0
        self.n_points = 40
        
    def compare_training_time(self, n_samples=20, n_timesteps=10):
        """对比训练时间"""
        print("=== 训练时间对比 ===")
        
        # 方法1: GPR方法
        print("\n方法1 (GPR) 训练时间测试...")
        start_time = time.time()
        try:
            # 简化的GPR训练测试
            param_ranges = {
                'viscosity': [0.01, 0.1],
                'velocity': [0.5, 2.0],
                'temperature': [293, 373]
            }
            
            # 生成少量训练数据
            train_params, _ = LHS_pod.latin_hypercube_sampling(n_samples, param_ranges)
            time_points = np.linspace(0, 10, n_timesteps)
            
            snapshots = []
            snapshot_params = []
            for params in train_params:
                for t in time_points:
                    field = LHS_pod.full_order_model(params, t, self.n_points)
                    snapshots.append(field.flatten())
                    snapshot_params.append([params['viscosity'], params['velocity'], params['temperature'], t])
            
            snapshot_matrix = np.array(snapshots).T
            snapshot_params = np.array(snapshot_params)
            
            # 简化的POD计算
            U, s, VT = np.linalg.svd(snapshot_matrix, full_matrices=False)
            n_modes = min(5, len(s))  # 只使用5个模态
            pod_modes = U[:, :n_modes]
            pod_coeffs = pod_modes.T @ snapshot_matrix
            
            # 简化的GPR训练
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel
            
            param_mins = np.min(snapshot_params, axis=0)
            param_maxs = np.max(snapshot_params, axis=0)
            normalized_params = (snapshot_params - param_mins) / (param_maxs - param_mins)
            
            kernel = 1.0 * RBF(length_scale=[1.0, 1.0, 1.0, 1.0]) + WhiteKernel(noise_level=0.1)
            
            for i in range(n_modes):
                y = pod_coeffs[i, :]
                gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2)
                gp_model.fit(normalized_params, y)
            
            gpr_time = time.time() - start_time
            print(f"GPR方法训练时间: {gpr_time:.2f}秒")
            
        except Exception as e:
            print(f"GPR方法训练失败: {e}")
            gpr_time = float('inf')
        
        # 方法2: RBF方法
        print("\n方法2 (RBF) 训练时间测试...")
        start_time = time.time()
        try:
            # 使用LHS_pod的方法
            param_ranges = {
                'viscosity': [0.01, 0.1],
                'velocity': [0.5, 2.0],
                'temperature': [293, 373]
            }
            
            train_params, param_names = LHS_pod.latin_hypercube_sampling(n_samples, param_ranges)
            time_points = np.linspace(0, 10, n_timesteps)
            
            snapshots = []
            snapshot_params = []
            for params in train_params:
                for t in time_points:
                    field = LHS_pod.full_order_model(params, t, self.n_points)
                    snapshots.append(field.flatten())
                    snapshot_params.append([params['viscosity'], params['velocity'], params['temperature'], t])
            
            snapshot_matrix = np.array(snapshots).T
            snapshot_params = np.array(snapshot_params)
            
            # POD分解
            U, s, VT = np.linalg.svd(snapshot_matrix, full_matrices=False)
            n_modes = min(5, len(s))
            pod_modes = U[:, :n_modes]
            pod_coeffs = pod_modes.T @ snapshot_matrix
            
            # RBF插值器
            param_mins = np.min(snapshot_params, axis=0)
            param_maxs = np.max(snapshot_params, axis=0)
            normalized_params = (snapshot_params - param_mins) / (param_maxs - param_mins)
            
            rbf_interpolators = []
            for i in range(n_modes):
                coeffs = pod_coeffs[i, :]
                rbf = Rbf(normalized_params[:, 0], normalized_params[:, 1], 
                         normalized_params[:, 2], normalized_params[:, 3], coeffs, function='thin_plate')
                rbf_interpolators.append(rbf)
            
            rbf_time = time.time() - start_time
            print(f"RBF方法训练时间: {rbf_time:.2f}秒")
            
        except Exception as e:
            print(f"RBF方法训练失败: {e}")
            rbf_time = float('inf')
        
        # 对比结果
        print(f"\n训练时间对比:")
        print(f"GPR方法: {gpr_time:.2f}秒")
        print(f"RBF方法: {rbf_time:.2f}秒")
        if gpr_time != float('inf') and rbf_time != float('inf'):
            speedup = gpr_time / rbf_time
            print(f"RBF方法比GPR方法快 {speedup:.2f}倍")
        
        return gpr_time, rbf_time
    
    def compare_prediction_accuracy(self):
        """对比预测精度"""
        print("\n=== 预测精度对比 ===")
        
        # 生成真实解
        true_field = LHS_pod.full_order_model(self.test_params, self.test_time, self.n_points)
        
        # 方法1: GPR预测 (简化版本)
        try:
            # 这里需要实际的GPR模型，暂时跳过
            gpr_error = float('inf')
            print("GPR方法预测精度测试需要训练好的模型")
        except:
            gpr_error = float('inf')
        
        # 方法2: RBF预测
        try:
            # 使用LHS_pod的方法进行预测
            # 这里需要实际的RBF模型，暂时跳过
            rbf_error = float('inf')
            print("RBF方法预测精度测试需要训练好的模型")
        except:
            rbf_error = float('inf')
        
        return gpr_error, rbf_error
    
    def compare_memory_usage(self):
        """对比内存使用"""
        print("\n=== 内存使用对比 ===")
        
        # 估算内存使用
        n_samples = 100
        n_timesteps = 50
        n_points = 40
        
        # GPR方法内存估算
        # 每个GP模型大约需要 O(n_samples^2) 内存
        gpr_memory = n_samples * n_samples * 8  # 8字节/浮点数
        print(f"GPR方法估算内存: {gpr_memory/1024/1024:.2f} MB")
        
        # RBF方法内存估算
        # RBF插值器相对较小
        rbf_memory = n_samples * 100  # 估算值
        print(f"RBF方法估算内存: {rbf_memory/1024/1024:.2f} MB")
        
        return gpr_memory, rbf_memory
    
    def compare_features(self):
        """对比功能特性"""
        print("\n=== 功能特性对比 ===")
        
        features = {
            '方法': ['GPR方法', 'RBF方法'],
            '不确定性量化': ['✓', '✗'],
            '自适应超参数': ['✓', '✗'],
            '物理约束校正': ['✓', '✗'],
            'DMD增强': ['✓', '✗'],
            '增量计算': ['✓', '✗'],
            '计算速度': ['慢', '快'],
            '内存需求': ['高', '低'],
            '实现复杂度': ['高', '低'],
            '可视化功能': ['基础', '丰富']
        }
        
        print("功能特性对比表:")
        for feature, values in features.items():
            if feature != '方法':
                print(f"{feature:15}: {values[0]:10} | {values[1]:10}")
        
        return features
    
    def generate_recommendations(self):
        """生成使用建议"""
        print("\n=== 使用建议 ===")
        
        print("1. 选择GPR方法的情况:")
        print("   - 需要高精度预测")
        print("   - 需要不确定性量化")
        print("   - 参数空间复杂或高维")
        print("   - 有足够的计算资源")
        print("   - 需要物理约束校正")
        
        print("\n2. 选择RBF方法的情况:")
        print("   - 计算资源有限")
        print("   - 需要快速原型验证")
        print("   - 参数空间相对简单")
        print("   - 需要丰富的可视化")
        print("   - 对精度要求不是特别高")
        
        print("\n3. 混合使用建议:")
        print("   - 使用RBF方法进行快速探索")
        print("   - 使用GPR方法进行最终精确预测")
        print("   - 根据具体应用场景选择合适方法")

def main():
    """主函数"""
    print("=== POD/ROM方法对比分析 ===")
    
    comparator = MethodComparison()
    
    # 1. 训练时间对比
    gpr_time, rbf_time = comparator.compare_training_time()
    
    # 2. 预测精度对比
    gpr_error, rbf_error = comparator.compare_prediction_accuracy()
    
    # 3. 内存使用对比
    gpr_memory, rbf_memory = comparator.compare_memory_usage()
    
    # 4. 功能特性对比
    features = comparator.compare_features()
    
    # 5. 使用建议
    comparator.generate_recommendations()
    
    print("\n=== 总结 ===")
    print("GPR方法 (LHS_pod_pro.py) 更适合:")
    print("- 高精度要求的应用")
    print("- 复杂的参数空间")
    print("- 需要不确定性估计的场景")
    
    print("\nRBF方法 (LHS_pod.py) 更适合:")
    print("- 快速原型开发")
    print("- 计算资源有限的环境")
    print("- 需要丰富可视化的场景")

if __name__ == "__main__":
    main() 