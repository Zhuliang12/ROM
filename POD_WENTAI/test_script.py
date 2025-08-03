#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入主脚本
import LHS_pod_pro

print("=== 测试模型文件命名 ===")

# 检查模型目录
model_dir = "models"
if os.path.exists(model_dir):
    print(f"模型目录存在: {model_dir}")
    
    # 列出所有模型文件
    all_files = os.listdir(model_dir)
    simulated_files = [f for f in all_files if f.startswith('simulated_data_rom_model_iter_') and f.endswith('.pkl')]
    real_data_files = [f for f in all_files if f.startswith('real_data_rom_model') and f.endswith('.pkl')]
    
    print(f"模拟数据模型文件: {simulated_files}")
    print(f"实际数据模型文件: {real_data_files}")
    
    # 测试实际数据训练（如果还没有模型的话）
    if not real_data_files:
        print("\n=== 开始实际数据训练测试 ===")
        try:
            rom_model, model_info = LHS_pod_pro.train_with_real_data()
            
            if rom_model is not None:
                print("\n=== 训练成功 ===")
                print(f"模型信息: {model_info}")
                
                # 测试预测
                test_params = {
                    'power': 30000,
                    'V0': 0.5,
                    'time': 1.0
                }
                
                pred_result = LHS_pod_pro.predict_with_real_data_model(test_params)
                if pred_result is not None:
                    print(f"预测成功，结果形状: {pred_result.shape}")
                    print(f"预测值范围: [{pred_result.min():.6f}, {pred_result.max():.6f}]")
                else:
                    print("预测失败")
            else:
                print("训练失败")
                
        except Exception as e:
            print(f"错误: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("实际数据模型已存在，跳过训练")
        
else:
    print("模型目录不存在，将创建新目录")

print("\n=== 模型文件命名测试完成 ===")
print("模拟数据模型使用前缀: simulated_data_rom_model_iter_")
print("实际数据模型使用前缀: real_data_rom_model") 