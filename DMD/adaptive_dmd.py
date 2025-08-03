import numpy as np
from scipy.linalg import svd, eig
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import os
import time

class AdaptiveDMD:
    """
    自适应DMD类，实现基于交叉验证和信息准则的模态数选择
    """
    
    def __init__(self, max_modes=None, cv_folds=5, regularization=0.0):
        """
        初始化自适应DMD
        
        参数:
        - max_modes: 最大模态数，None表示使用所有奇异值
        - cv_folds: 交叉验证折数
        - regularization: 正则化参数
        """
        self.max_modes = max_modes
        self.cv_folds = cv_folds
        self.regularization = regularization
        self.best_r = None
        self.cv_scores = None
        self.aic_scores = None
        self.bic_scores = None
        
    def compute_aic(self, reconstruction_error, n_modes, n_samples):
        """
        计算AIC信息准则
        
        参数:
        - reconstruction_error: 重构误差
        - n_modes: 模态数
        - n_samples: 样本数
        
        返回:
        - aic_score: AIC分数
        """
        # AIC = 2k - 2ln(L)，其中k是参数个数，L是似然函数
        # 对于DMD，参数个数 = 模态数 * (空间维度 + 1)
        k = n_modes * (self.Phi.shape[0] + 1) if hasattr(self, 'Phi') else n_modes * 1000
        mse = np.mean(reconstruction_error**2)
        log_likelihood = -0.5 * n_samples * np.log(2 * np.pi * mse) - 0.5 * n_samples
        aic_score = 2 * k - 2 * log_likelihood
        return aic_score
    
    def compute_bic(self, reconstruction_error, n_modes, n_samples):
        """
        计算BIC信息准则
        
        参数:
        - reconstruction_error: 重构误差
        - n_modes: 模态数
        - n_samples: 样本数
        
        返回:
        - bic_score: BIC分数
        """
        # BIC = ln(n)k - 2ln(L)
        k = n_modes * (self.Phi.shape[0] + 1) if hasattr(self, 'Phi') else n_modes * 1000
        mse = np.mean(reconstruction_error**2)
        log_likelihood = -0.5 * n_samples * np.log(2 * np.pi * mse) - 0.5 * n_samples
        bic_score = np.log(n_samples) * k - 2 * log_likelihood
        return bic_score
    
    def cross_validate_dmd(self, snapshots, max_modes_to_test=None):
        """
        交叉验证DMD性能
        
        参数:
        - snapshots: 快照矩阵
        - max_modes_to_test: 测试的最大模态数
        
        返回:
        - best_r: 最优模态数
        - cv_scores: 交叉验证分数
        """
        print("开始交叉验证DMD模态数选择...")
        
        # 构建时间偏移矩阵
        X = snapshots[:, :-1]
        X_prime = snapshots[:, 1:]
        
        # SVD分解
        U, s, Vt = svd(X, full_matrices=False)
        
        # 确定测试的模态数范围
        if max_modes_to_test is None:
            max_modes_to_test = min(len(s), 50)  # 限制最大测试模态数
        
        # 时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        cv_scores = []
        aic_scores = []
        bic_scores = []
        
        for r in range(1, max_modes_to_test + 1):
            print(f"测试模态数: {r}/{max_modes_to_test}")
            
            # 截断SVD
            Ur = U[:, :r]
            Sr = np.diag(s[:r])
            Vtr = Vt[:r, :]
            
            # 交叉验证
            fold_scores = []
            
            for train_idx, val_idx in tscv.split(X.T):
                # 分割训练和验证数据
                X_train = X[:, train_idx]
                X_prime_train = X_prime[:, train_idx]
                X_val = X[:, val_idx]
                X_prime_val = X_prime[:, val_idx]
                
                # 在训练数据上重新计算SVD
                U_train, s_train, Vt_train = svd(X_train, full_matrices=False)
                
                # 使用训练数据的SVD结果
                Ur_train = U_train[:, :r]
                Sr_train = np.diag(s_train[:r])
                Vtr_train = Vt_train[:r, :]
                
                # 计算投影矩阵（添加正则化）
                A_tilde = Ur_train.T @ X_prime_train @ Vtr_train.T @ np.linalg.inv(Sr_train)
                if self.regularization > 0:
                    A_tilde += self.regularization * np.eye(A_tilde.shape[0])
                
                # 特征分解
                eigenvalues, W = eig(A_tilde)
                
                # 计算DMD模态
                Phi = X_prime_train @ Vtr_train.T @ np.linalg.inv(Sr_train) @ W
                
                # 计算初始幅值
                b = np.linalg.pinv(Phi) @ X_train[:, 0]
                
                # 在验证集上重构
                reconstructed_val = np.zeros_like(X_val)
                for t in range(X_val.shape[1]):
                    time_dynamics = b * np.power(eigenvalues, t)
                    reconstructed_val[:, t] = Phi @ time_dynamics
                
                # 计算验证误差
                error = np.real(X_val - reconstructed_val)
                mse = np.mean(error**2)
                fold_scores.append(mse)
            
            # 平均交叉验证分数
            avg_score = np.mean(fold_scores)
            cv_scores.append(avg_score)
            
            # 计算信息准则（使用最后一次重构结果）
            # 使用最后一次验证集的重构误差来计算信息准则
            reconstruction_error = np.real(X_val - reconstructed_val)  # 使用验证集重构
            aic_score = self.compute_aic(reconstruction_error.flatten(), r, X_val.size)
            bic_score = self.compute_bic(reconstruction_error.flatten(), r, X_val.size)
            aic_scores.append(aic_score)
            bic_scores.append(bic_score)
        
        # 选择最优模态数（最小化交叉验证误差）
        best_r = np.argmin(cv_scores) + 1
        
        self.cv_scores = cv_scores
        self.aic_scores = aic_scores
        self.bic_scores = bic_scores
        self.best_r = best_r
        
        print(f"交叉验证完成，最优模态数: {best_r}")
        print(f"交叉验证MSE: {cv_scores[best_r-1]:.6f}")
        
        return best_r, cv_scores
    
    def fit(self, snapshots, dt=0.1):
        """
        拟合自适应DMD模型
        
        参数:
        - snapshots: 快照矩阵
        - dt: 时间步长
        
        返回:
        - Phi: DMD模态矩阵
        - eigenvalues: DMD特征值
        - b: 初始幅值
        - r: 最优模态数
        """
        print("开始自适应DMD拟合...")
        start_time = time.time()
        
        # 交叉验证选择最优模态数
        best_r, _ = self.cross_validate_dmd(snapshots)
        
        # 使用最优模态数构建最终模型
        X = snapshots[:, :-1]
        X_prime = snapshots[:, 1:]
        
        # SVD分解
        U, s, Vt = svd(X, full_matrices=False)
        
        # 使用最优模态数
        Ur = U[:, :best_r]
        Sr = np.diag(s[:best_r])
        Vtr = Vt[:best_r, :]
        
        # 计算投影矩阵
        A_tilde = Ur.T @ X_prime @ Vtr.T @ np.linalg.inv(Sr)
        if self.regularization > 0:
            A_tilde += self.regularization * np.eye(A_tilde.shape[0])
        
        # 特征分解
        eigenvalues, W = eig(A_tilde)
        
        # 计算DMD模态
        Phi = X_prime @ Vtr.T @ np.linalg.inv(Sr) @ W
        
        # 计算初始幅值
        b = np.linalg.pinv(Phi) @ X[:, 0]
        
        # 保存模型参数
        self.Phi = Phi
        self.eigenvalues = eigenvalues
        self.b = b
        self.r = best_r
        self.dt = dt
        
        print(f"自适应DMD拟合完成! 耗时: {time.time()-start_time:.2f}s")
        print(f"最终模态数: {best_r}")
        
        return Phi, eigenvalues, b, best_r
    
    def reconstruct(self, nt):
        """
        重构原始数据
        
        参数:
        - nt: 时间步数
        
        返回:
        - reconstructed: 重构数据
        """
        reconstructed = np.zeros((self.Phi.shape[0], nt), dtype=np.complex128)
        time_dynamics = np.zeros((self.r, nt), dtype=np.complex128)
        
        for t in range(nt):
            time_dynamics[:, t] = self.b * np.power(self.eigenvalues, t)
        
        reconstructed = self.Phi @ time_dynamics
        return reconstructed
    
    def predict(self, nt_train, predict_steps=50):
        """
        预测未来状态
        
        参数:
        - nt_train: 训练时间步数
        - predict_steps: 预测步数
        
        返回:
        - predicted_states: 预测状态
        - t_predict: 预测时间序列
        """
        t_predict = np.arange(nt_train, nt_train + predict_steps)
        predicted_states = np.zeros((self.Phi.shape[0], predict_steps), dtype=np.complex128)
        
        for i, t in enumerate(t_predict):
            time_dynamics = self.b * np.power(self.eigenvalues, t)
            predicted_states[:, i] = self.Phi @ time_dynamics
        
        return predicted_states, t_predict 