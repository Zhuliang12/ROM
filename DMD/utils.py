import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

def plot_mode_selection_analysis(cv_scores, aic_scores, bic_scores, best_r, save_path=None):
    """
    可视化模态选择过程
    
    参数:
    - cv_scores: 交叉验证分数
    - aic_scores: AIC分数
    - bic_scores: BIC分数
    - best_r: 最优模态数
    - save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 模态数范围
    modes_range = range(1, len(cv_scores) + 1)
    
    # 1. 交叉验证分数
    ax1 = axes[0, 0]
    ax1.plot(modes_range, cv_scores, 'b-o', linewidth=2, markersize=6)
    ax1.axvline(x=best_r, color='red', linestyle='--', alpha=0.7, label=f'最优模态数: {best_r}')
    ax1.set_xlabel('模态数')
    ax1.set_ylabel('交叉验证MSE')
    ax1.set_title('交叉验证分数 vs 模态数')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. AIC分数
    ax2 = axes[0, 1]
    ax2.plot(modes_range, aic_scores, 'g-o', linewidth=2, markersize=6)
    aic_best = np.argmin(aic_scores) + 1
    ax2.axvline(x=aic_best, color='red', linestyle='--', alpha=0.7, label=f'AIC最优: {aic_best}')
    ax2.set_xlabel('模态数')
    ax2.set_ylabel('AIC分数')
    ax2.set_title('AIC信息准则 vs 模态数')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. BIC分数
    ax3 = axes[1, 0]
    ax3.plot(modes_range, bic_scores, 'm-o', linewidth=2, markersize=6)
    bic_best = np.argmin(bic_scores) + 1
    ax3.axvline(x=bic_best, color='red', linestyle='--', alpha=0.7, label=f'BIC最优: {bic_best}')
    ax3.set_xlabel('模态数')
    ax3.set_ylabel('BIC分数')
    ax3.set_title('BIC信息准则 vs 模态数')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 归一化比较
    ax4 = axes[1, 1]
    # 归一化分数到[0,1]范围
    cv_norm = (cv_scores - np.min(cv_scores)) / (np.max(cv_scores) - np.min(cv_scores))
    aic_norm = (aic_scores - np.min(aic_scores)) / (np.max(aic_scores) - np.min(aic_scores))
    bic_norm = (bic_scores - np.min(bic_scores)) / (np.max(bic_scores) - np.min(bic_scores))
    
    ax4.plot(modes_range, cv_norm, 'b-o', label='CV分数', linewidth=2, markersize=6)
    ax4.plot(modes_range, aic_norm, 'g-s', label='AIC分数', linewidth=2, markersize=6)
    ax4.plot(modes_range, bic_norm, 'm-^', label='BIC分数', linewidth=2, markersize=6)
    ax4.axvline(x=best_r, color='red', linestyle='--', alpha=0.7, label=f'选择模态数: {best_r}')
    ax4.set_xlabel('模态数')
    ax4.set_ylabel('归一化分数')
    ax4.set_title('归一化分数比较')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"模态选择分析图已保存: {save_path}")
    
    plt.show()
    plt.close(fig)

def save_mode_selection_results(cv_scores, aic_scores, bic_scores, best_r, 
                              eigenvalues, b, Phi, save_dir, model_name="adaptive_dmd"):
    """
    保存模态选择结果
    
    参数:
    - cv_scores: 交叉验证分数
    - aic_scores: AIC分数
    - bic_scores: BIC分数
    - best_r: 最优模态数
    - eigenvalues: DMD特征值
    - b: 初始幅值
    - Phi: DMD模态矩阵
    - save_dir: 保存目录
    - model_name: 模型名称
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存数值结果
        results = {
            'cv_scores': [float(x) for x in cv_scores],
            'aic_scores': [float(x) for x in aic_scores],
            'bic_scores': [float(x) for x in bic_scores],
            'best_r': int(best_r),
            'eigenvalues': [str(x) for x in eigenvalues.tolist()],
            'b': [str(x) for x in b.tolist()],
            'timestamp': datetime.now().isoformat()
        }
        
        # 保存为JSON格式
        json_path = os.path.join(save_dir, f"{model_name}_results.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 保存模型参数为numpy格式
        npz_path = os.path.join(save_dir, f"{model_name}_model.npz")
        np.savez(npz_path,
                 Phi=Phi,
                 eigenvalues=eigenvalues,
                 b=b,
                 r=best_r)
        
        # 保存文本信息
        txt_path = os.path.join(save_dir, f"{model_name}_info.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"自适应DMD模型信息\n")
            f.write(f"==================\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"最优模态数: {best_r}\n")
            f.write(f"交叉验证MSE: {cv_scores[best_r-1]:.6f}\n")
            f.write(f"AIC最优模态数: {np.argmin(aic_scores) + 1}\n")
            f.write(f"BIC最优模态数: {np.argmin(bic_scores) + 1}\n")
            f.write(f"Phi矩阵尺寸: {Phi.shape}\n")
            f.write(f"特征值数量: {len(eigenvalues)}\n")
            f.write(f"初始幅值数量: {len(b)}\n")
            f.write(f"\n特征值:\n")
            for i, val in enumerate(eigenvalues):
                f.write(f"  λ{i+1} = {val:.6f}\n")
            f.write(f"\n初始幅值:\n")
            for i, val in enumerate(b):
                f.write(f"  b{i+1} = {val:.6f}\n")
        
        print(f"模态选择结果已保存到: {save_dir}")
        print(f"  - {model_name}_results.json: 数值结果")
        print(f"  - {model_name}_model.npz: 模型参数")
        print(f"  - {model_name}_info.txt: 模型信息")
        
    except Exception as e:
        print(f"[ERROR] 模态选择结果保存失败: {e}")

def load_mode_selection_results(save_dir, model_name="adaptive_dmd"):
    """
    加载模态选择结果
    
    参数:
    - save_dir: 保存目录
    - model_name: 模型名称
    
    返回:
    - results: 结果字典
    - model_data: 模型数据
    """
    try:
        # 加载JSON结果
        json_path = os.path.join(save_dir, f"{model_name}_results.json")
        with open(json_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # 加载模型参数
        npz_path = os.path.join(save_dir, f"{model_name}_model.npz")
        model_data = np.load(npz_path)
        
        print(f"模态选择结果已从 {save_dir} 加载")
        print(f"  最优模态数: {results['best_r']}")
        print(f"  交叉验证MSE: {results['cv_scores'][results['best_r']-1]:.6f}")
        
        return results, model_data
        
    except Exception as e:
        print(f"[ERROR] 模态选择结果加载失败: {e}")
        return None, None

def analyze_mode_selection_performance(cv_scores, aic_scores, bic_scores, best_r):
    """
    分析模态选择性能
    
    参数:
    - cv_scores: 交叉验证分数
    - aic_scores: AIC分数
    - bic_scores: BIC分数
    - best_r: 最优模态数
    """
    print("\n===== 模态选择性能分析 =====")
    
    # 找到各种准则的最优模态数
    cv_best = np.argmin(cv_scores) + 1
    aic_best = np.argmin(aic_scores) + 1
    bic_best = np.argmin(bic_scores) + 1
    
    print(f"交叉验证最优模态数: {cv_best}")
    print(f"AIC最优模态数: {aic_best}")
    print(f"BIC最优模态数: {bic_best}")
    print(f"最终选择模态数: {best_r}")
    
    # 分析一致性
    criteria = [cv_best, aic_best, bic_best]
    unique_criteria = len(set(criteria))
    
    if unique_criteria == 1:
        print("✓ 所有准则一致选择相同模态数")
    elif unique_criteria == 2:
        print("⚠ 部分准则选择不同模态数")
    else:
        print("✗ 各准则选择差异较大")
    
    # 分析分数变化趋势
    cv_improvement = (cv_scores[0] - cv_scores[cv_best-1]) / cv_scores[0] * 100
    print(f"交叉验证分数改善: {cv_improvement:.2f}%")
    
    # 分析过拟合风险
    if best_r > len(cv_scores) // 2:
        print("⚠ 模态数较多，存在过拟合风险")
    else:
        print("✓ 模态数适中，过拟合风险较低")
    
    return {
        'cv_best': cv_best,
        'aic_best': aic_best,
        'bic_best': bic_best,
        'consistency': unique_criteria,
        'cv_improvement': cv_improvement
    } 