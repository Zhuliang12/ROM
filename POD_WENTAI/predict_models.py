#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import joblib
import os
import sys
from sklearn.gaussian_process import GaussianProcessRegressor

# 导入主脚本中的类
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import LHS_pod_pro
import LHS_pod  # 导入RBF模型支持

class ModelPredictor:
    """模型预测器"""
    
    def __init__(self):
        self.model_dir = "models"
        self.simulated_models = []
        self.real_data_models = []  # 修改为列表
        self.load_available_models()
    
    def load_available_models(self):
        """加载可用的模型"""
        if not os.path.exists(self.model_dir):
            print(f"模型目录不存在: {self.model_dir}")
            return
        
        # 查找模拟数据模型
        all_files = os.listdir(self.model_dir)
        simulated_files = [f for f in all_files if f.startswith('simulated_data_rom_model_iter_') and f.endswith('.pkl')]
        simulated_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        
        # 查找实际数据模型
        real_data_files = [f for f in all_files if 'real_data' in f and f.endswith('.pkl')]
        
        print("=== 可用模型 ===")
        print(f"模拟数据模型: {simulated_files}")
        print(f"实际数据模型: {real_data_files}")
        
        self.simulated_models = simulated_files
        self.real_data_models = real_data_files  # 保存所有实际数据模型
    
    def predict_with_simulated_model(self, model_file, params, t):
        """使用模拟数据模型预测"""
        try:
            model_path = os.path.join(self.model_dir, model_file)
            rom_model = LHS_pod_pro.GaussianProcessROM.load(model_path)
            
            # 预测
            pred_field = rom_model.predict(params, t)
            return pred_field
            
        except Exception as e:
            print(f"模拟数据模型预测失败: {e}")
            return None
    
    def predict_with_real_data_model(self, params_dict, model_file=None):
        """使用实际数据模型预测"""
        try:
            if not self.real_data_models:
                print("没有找到实际数据模型")
                return None
            
            if model_file is None:
                model_file = self.real_data_models[0]
            
            model_path = os.path.join(self.model_dir, model_file)
            
            # 根据模型文件名判断类型
            if 'rbf' in model_file.lower():
                # RBF模型 (来自LHS_pod.py)
                print(f"使用RBF模型: {model_file}")
                model_data = joblib.load(model_path)
                rom_model = LHS_pod.RealDataReducedOrderModel(
                    model_data['pod_modes'],
                    model_data['rbf_interpolators'],
                    model_data['param_mins'],
                    model_data['param_maxs']
                )
                # RBF模型预测
                pred_field = rom_model.predict(params_dict)
            else:
                # GPR模型 (来自LHS_pod_pro.py)
                print(f"使用GPR模型: {model_file}")
                rom_model = LHS_pod_pro.GaussianProcessROM.load(model_path)
                # GPR模型预测
                pred_field = rom_model.predict_real_data(params_dict, params_dict['time'])
            
            return pred_field
            
        except Exception as e:
            print(f"实际数据模型预测失败: {e}")
            return None
    
    def interactive_prediction(self):
        """交互式预测"""
        print("\n=== 模型预测 ===")
        
        if not self.simulated_models and not self.real_data_models:
            print("没有找到任何可用的模型")
            return
        
        # 选择模型类型
        print("请选择模型类型:")
        if self.simulated_models:
            print("1. 模拟数据模型")
        if self.real_data_models:
            print("2. 实际数据模型")
        
        choice = input("请输入选择 (1 或 2): ").strip()
        
        if choice == "1" and self.simulated_models:
            self.predict_with_simulated_model_interactive()
        elif choice == "2" and self.real_data_models:
            self.predict_with_real_data_model_interactive()
        else:
            print("无效选择")
    
    def predict_with_simulated_model_interactive(self):
        """交互式模拟数据模型预测"""
        print(f"\n可用模拟数据模型: {self.simulated_models}")
        
        if len(self.simulated_models) == 1:
            model_file = self.simulated_models[0]
        else:
            model_idx = input(f"请选择模型 (0-{len(self.simulated_models)-1}): ").strip()
            try:
                model_idx = int(model_idx)
                model_file = self.simulated_models[model_idx]
            except:
                print("无效选择")
                return
        
        # 输入参数
        print("\n请输入参数:")
        try:
            viscosity = float(input("粘度 (0.01-0.1): "))
            velocity = float(input("速度 (0.5-2.0): "))
            temperature = float(input("温度 (293-373): "))
            time = float(input("时间 (0-10): "))
        except:
            print("参数输入错误")
            return
        
        params = {
            'viscosity': viscosity,
            'velocity': velocity,
            'temperature': temperature
        }
        
        # 预测
        print(f"\n使用模型 {model_file} 进行预测...")
        result = self.predict_with_simulated_model(model_file, params, time)
        
        if result is not None:
            print(f"预测成功!")
            print(f"结果形状: {result.shape}")
            print(f"结果范围: [{result.min():.6f}, {result.max():.6f}]")
            print(f"结果均值: {result.mean():.6f}")
            print(f"结果标准差: {result.std():.6f}")
        else:
            print("预测失败")
    
    def predict_with_real_data_model_interactive(self):
        """交互式实际数据模型预测"""
        print(f"\n可用实际数据模型: {self.real_data_models}")
        if len(self.real_data_models) == 1:
            model_file = self.real_data_models[0]
        else:
            model_idx = input(f"请选择模型 (0-{len(self.real_data_models)-1}): ").strip()
            try:
                model_idx = int(model_idx)
                model_file = self.real_data_models[model_idx]
            except:
                print("无效选择")
                return
        
        # 输入参数
        print("\n请输入参数:")
        try:
            power = float(input("功率 (10000-50000): "))
            V0 = float(input("V0 (0.1-0.2): "))
            time = float(input("时间 (0-5): "))
        except:
            print("参数输入错误")
            return
        
        params = {
            'power': power,
            'V0': V0,
            'time': time
        }
        
        # 预测
        print(f"\n使用模型 {model_file} 进行预测...")
        result = self.predict_with_real_data_model(params, model_file)
        
        if result is not None:
            print(f"预测成功!")
            print(f"结果形状: {result.shape}")
            print(f"结果范围: [{result.min():.6f}, {result.max():.6f}]")
            print(f"结果均值: {result.mean():.6f}")
            print(f"结果标准差: {result.std():.6f}")
        else:
            print("预测失败")
    
    def batch_prediction(self):
        """批量预测示例"""
        print("\n=== 批量预测示例 ===")
        
        # 模拟数据批量预测
        if self.simulated_models:
            print("\n1. 模拟数据批量预测:")
            model_file = self.simulated_models[0]
            
            test_params = [
                {'viscosity': 0.055, 'velocity': 1.6, 'temperature': 320},
                {'viscosity': 0.03, 'velocity': 1.2, 'temperature': 350},
                {'viscosity': 0.08, 'velocity': 1.8, 'temperature': 300}
            ]
            
            times = [1.0, 5.0, 10.0]
            
            for i, params in enumerate(test_params):
                for t in times:
                    result = self.predict_with_simulated_model(model_file, params, t)
                    if result is not None:
                        print(f"参数{i+1}, 时间{t}s: 形状{result.shape}, 范围[{result.min():.3f}, {result.max():.3f}]")
        
        # 实际数据批量预测
        if self.real_data_models:
            print("\n2. 实际数据批量预测:")
            
            test_params = [
                {'power': 30000, 'V0': 0.15, 'time': 1.0},
                {'power': 40000, 'V0': 0.18, 'time': 2.5},
                {'power': 20000, 'V0': 0.12, 'time': 4.0}
            ]
            
            for i, params in enumerate(test_params):
                result = self.predict_with_real_data_model(params)
                if result is not None:
                    print(f"参数{i+1}: 形状{result.shape}, 范围[{result.min():.3f}, {result.max():.3f}]")

def main():
    """主函数"""
    predictor = ModelPredictor()
    
    print("=== POD/ROM 模型预测工具 ===")
    
    while True:
        print("\n请选择操作:")
        print("1. 交互式预测")
        print("2. 批量预测示例")
        print("3. 退出")
        
        choice = input("请输入选择 (1-3): ").strip()
        
        if choice == "1":
            predictor.interactive_prediction()
        elif choice == "2":
            predictor.batch_prediction()
        elif choice == "3":
            print("退出程序")
            break
        else:
            print("无效选择")

if __name__ == "__main__":
    main() 