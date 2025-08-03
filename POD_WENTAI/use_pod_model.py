import numpy as np
import matplotlib.pyplot as plt
import os
from LHS_pod import load_pod_model, predict_with_pod, full_order_model
import time

def plot_comparison(true_field, pred_field, params, t):
    """绘制对比图"""
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    # 绘图参数
    vmin = min(true_field.min(), pred_field.min())
    vmax = max(true_field.max(), pred_field.max())
    
    # 真实场
    im1 = axs[0].imshow(true_field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
    axs[0].set_title(f"全阶模型\n粘度: {params['viscosity']:.3f}, 速度: {params['velocity']:.2f}\n温度: {params['temperature']:.1f}K, 时间: {t:.1f}s")
    plt.colorbar(im1, ax=axs[0])
    
    # 预测场
    im2 = axs[1].imshow(pred_field, cmap='jet', origin='lower', vmin=vmin, vmax=vmax)
    axs[1].set_title("POD模型预测")
    plt.colorbar(im2, ax=axs[1])
    
    # 误差场
    error = np.abs(true_field - pred_field)
    im3 = axs[2].imshow(error, cmap='viridis', origin='lower')
    axs[2].set_title(f"绝对误差\n最大误差: {error.max():.4f}")
    plt.colorbar(im3, ax=axs[2])
    
    plt.tight_layout()
    plt.show()

def load_pod_model(file_name='full_order_pod_model.npz'):
    """加载POD模型"""
    load_path = os.path.join("heat_sample", "POD_WENTAI", "models", file_name)
    try:
        data = np.load(load_path)
        return (data['pod_basis'], data['singular_values'], 
                data['pod_coeffs'], data['snapshot_params'],
                data['max_val'], data['n_modes'])
    except Exception as e:
        print(f"加载POD模型时出错: {e}")
        return None, None, None, None, None, None

def main():
    # 加载保存的POD模型
    print("\n========== POD模型加载 ==========")
    print("正在加载POD模型文件...")
    pod_basis, s, pod_coeffs, snapshot_params, max_val, n_modes = load_pod_model()
    
    if pod_basis is None:
        print("错误:无法加载POD模型!")
        return
    
    print(f"模型加载成功！")
    print(f"- 使用的模态数：{n_modes}")
    print(f"- POD基函数形状:{pod_basis.shape}")
    print(f"- 训练快照数量：{snapshot_params.shape[0]}")
    
    # 设置预测参数
    test_cases = [
        {
            'params': {
                'viscosity': 0.05,
                'velocity': 1.5,
                'temperature': 330
            },
            'time': 5.0
        },
        {
            'params': {
                'viscosity': 0.08,
                'velocity': 1.0,
                'temperature': 350
            },
            'time': 2.5
        }
    ]
    
    # 对每个测试用例进行预测和对比
    for i, case in enumerate(test_cases, 1):
        params = case['params']
        t = case['time']
        
        print(f"\n========== 测试用例 {i} ==========")
        print(f"参数设置:")
        print(f"- 粘度: {params['viscosity']:.3f}")
        print(f"- 速度: {params['velocity']:.2f}")
        print(f"- 温度: {params['temperature']:.1f}K")
        print(f"- 时间: {t:.1f}s")
        
        # POD模型预测
        print("\n1. POD模型预测")
        print("- 使用参数插值计算POD系数...")
        start_time = time.time()
        pred_field = predict_with_pod(params, t, pod_basis, pod_coeffs, 
                                    snapshot_params, max_val=max_val, n_modes=n_modes)
        pod_time = time.time() - start_time
        print(f"- POD预测完成，耗时: {pod_time:.4f}秒")
        
        # 全阶模型计算（用于对比）
        print("\n2. 全阶模型计算（仅用于对比验证）")
        print("- 运行全阶模型...")
        start_time = time.time()
        true_field = full_order_model(params, t)
        fom_time = time.time() - start_time
        print(f"- 全阶模型计算完成，耗时: {fom_time:.4f}秒")
        
        # 计算误差
        if pred_field is not None and true_field is not None:
            rel_error = np.mean(np.abs((pred_field - true_field)/true_field)) * 100
            max_error = np.max(np.abs((pred_field - true_field)/true_field)) * 100
            
            print("\n3. 性能对比")
            print(f"- POD模型计算时间: {pod_time:.4f}秒")
            print(f"- 全阶模型计算时间: {fom_time:.4f}秒")
            print(f"- 计算加速比: {fom_time/pod_time:.2f}倍")
            print("\n4. 精度分析")
            print(f"- 平均相对误差: {rel_error:.4f}%")
            print(f"- 最大相对误差: {max_error:.4f}%")
            
            # 绘制对比图
            plot_comparison(true_field, pred_field, params, t)

def parameter_sweep():
    """参数扫描示例"""
    # 加载POD模型
    print("\n========== POD模型加载 ==========")
    pod_basis, s, pod_coeffs, snapshot_params, max_val, n_modes = load_pod_model()
    
    if pod_basis is None:
        return
    
    print(f"模型加载成功！使用的模态数：{n_modes}")
    
    # 设置基准参数
    base_params = {
        'viscosity': 0.05,
        'velocity': 1.5,
        'temperature': 330
    }
    base_time = 5.0
    
    # 扫描粘度参数
    viscosities = np.linspace(0.01, 0.1, 10)
    results = []
    
    print("\n========== 参数扫描 ==========")
    print(f"扫描范围：粘度 {viscosities[0]:.3f} -> {viscosities[-1]:.3f}")
    print("使用POD模型进行快速预测...")
    
    start_time = time.time()
    for i, visc in enumerate(viscosities):
        params = base_params.copy()
        params['viscosity'] = visc
        
        # POD预测
        field = predict_with_pod(params, base_time, pod_basis, pod_coeffs,
                               snapshot_params, max_val=max_val, n_modes=n_modes)
        
        # 保存场的某个特征值（例如最大值）
        results.append(np.max(field))
        print(f"- 进度: {(i+1)/len(viscosities)*100:.1f}%", end='\r')
    
    total_time = time.time() - start_time
    print(f"\n扫描完成! 总耗时: {total_time:.2f}秒")
    print(f"平均每个预测耗时: {total_time/len(viscosities):.4f}秒")
    
    # 绘制参数扫描结果
    plt.figure(figsize=(10, 6))
    plt.plot(viscosities, results, 'b-o')
    plt.xlabel('粘度')
    plt.ylabel('场强度最大值')
    plt.title('粘度参数扫描结果')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    print("1. 运行测试用例")
    print("2. 执行参数扫描")
    choice = input("请选择功能 (1/2): ")
    
    if choice == '1':
        main()
    elif choice == '2':
        parameter_sweep()
    else:
        print("无效的选择！") 