# LHS_POD 分析程序说明文档

## 程序概述
`LHS_pod.py` 是一个结合拉丁超立方采样(LHS)和适当正交分解(POD)的数据分析程序。该程序用于降维分析和参数采样，特别适用于大规模数值模拟数据的处理。

## 函数说明

### 1. load_data(csv_file)
**功能**: 从CSV文件读取数据
- **输入参数**: 
  - csv_file: CSV文件路径
- **返回值**: 
  - numpy数组，包含从第4列开始的数值数据
- **特点**:
  - 使用pandas进行稳定的CSV读取
  - 包含错误处理机制
  - 自动跳过前3列非数值数据

### 2. normalize_data(data)
**功能**: 数据归一化处理
- **输入参数**:
  - data: 需要归一化的数据数组
- **返回值**:
  - normalized_data: 归一化后的数据
  - max_val: 用于归一化的最大值
- **处理方法**:
  - 使用最大值归一化
  - 保留归一化因子以便后续反归一化

### 3. create_pod_model(data, energy_threshold=0.9999)
**功能**: 创建POD降维模型
- **输入参数**:
  - data: 训练数据矩阵 (空间点数 × 时间步数)
  - energy_threshold: 能量阈值（默认0.9999）
- **返回值**:
  - pod_basis: POD基函数
  - s: 奇异值
  - VT: 右奇异向量
  - n_modes: 选择的模态数
- **主要步骤**:
  1. 执行SVD分解
  2. 计算能量占比
  3. 根据能量阈值选择模态数
  4. 构建POD基函数

### 4. plot_pod_analysis(s, n_modes, dataset_name)
**功能**: 绘制POD分析结果图表
- **输入参数**:
  - s: 奇异值数组
  - n_modes: 选择的模态数
  - dataset_name: 数据集名称
- **输出**:
  - 在 'pic' 目录下保存分析图表
- **图表内容**:
  1. 奇异值衰减曲线（对数尺度）
  2. 能量分布图（单个模态能量和累积能量）
- **特点**:
  - 自动创建保存目录
  - 支持中文显示
  - 包含详细的图表标注

### 5. full_order_model(params, t, n_points=40)
**功能**: 计算全阶模型的结果
- **输入参数**:
  - params: 模型参数数组，包含所有输入参数
  - t: 时间点
  - n_points: 计算点数（默认40）
- **返回值**:
  - result: 全阶模型计算结果
- **主要步骤**:
  1. 根据输入参数设置模型条件
  2. 执行全阶模型计算
  3. 返回计算结果
- **说明**:
  - 这是原始的高保真度模型
  - 用于生成训练数据和验证数据
  - 计算成本较高，是POD降阶的目标模型

### 6. save_pod_model(pod_basis, s, mean_field=None, max_val=None, n_modes=None, file_name='pod_model.npz')
**功能**: 保存POD降阶模型到文件
- **输入参数**:
  - pod_basis: POD基函数矩阵
  - s: 奇异值数组
  - mean_field: 平均场（可选）
  - max_val: 归一化因子（可选）
  - n_modes: 使用的模态数（可选）
  - file_name: 保存的文件名
- **保存位置**:
  - 目录: `heat_sample/POD_WENTAI/models/`
  - 格式: numpy的npz格式
- **保存内容**:
  - POD基函数
  - 奇异值
  - 平均场（如果有）
  - 归一化因子
  - 使用的模态数

### 7. load_pod_model(file_name='pod_model.npz')
**功能**: 从文件加载POD模型
- **输入参数**:
  - file_name: 模型文件名
- **返回值**:
  - pod_basis: POD基函数
  - s: 奇异值
  - mean_field: 平均场
  - max_val: 归一化因子
  - n_modes: 使用的模态数
- **特点**:
  - 自动处理缺失的平均场
  - 包含完整的错误处理
  - 提供加载状态反馈

### 8. predict_with_pod(params, t, pod_basis, mean_field=None, max_val=1.0, n_modes=None)
**功能**: 使用POD模型进行预测
- **输入参数**:
  - params: 输入参数字典
  - t: 时间点
  - pod_basis: POD基函数
  - mean_field: 平均场（可选）
  - max_val: 归一化因子
  - n_modes: 使用的模态数
- **返回值**:
  - predicted_field: 预测的物理场
- **处理步骤**:
  1. 使用全阶模型计算初始场
  2. 数据归一化
  3. 减去平均场（如果有）
  4. 计算POD系数
  5. 重构物理场
  6. 加回平均场
  7. 反归一化
- **特点**:
  - 支持部分模态预测
  - 自动处理数据形状
  - 包含错误处理机制

### 9. main()
**功能**: 程序主函数，协调整个分析流程
- **主要步骤**:
  1. 设置LHS采样参数
  2. 生成LHS采样点
  3. 读取和处理原始数据
  4. 创建POD模型
  5. 生成分析图表
  6. 保存采样结果
- **错误处理**:
  - 包含完整的异常处理机制
  - 提供详细的进度提示

## 使用说明

### 运行环境要求
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyDOE2 import lhs
from scipy.optimize import minimize
from scipy.linalg import svd
```

### 运行方法
1. 确保数据文件位于正确位置
2. 运行程序：
```bash
python LHS_pod.py
```

### 输出文件
1. POD分析图表：
   - 保存位置：`heat_sample/POD_WENTAI/pic/`
   - 文件名：`{dataset_name}_LHS_POD分析.png`

2. LHS采样结果：
   - 保存位置：`heat_sample/POD_WENTAI/`
   - 文件名：`LHS_samples.csv`

3. POD模型文件：
   - 保存位置：`heat_sample/POD_WENTAI/models/`
   - 文件名：`{dataset_name}_pod_model.npz`

### 模型使用示例

1. 训练和保存模型：
```python
# 训练模型
pod_basis, s, VT, n_modes = create_pod_model(data, energy_threshold=0.9999)

# 保存模型
save_pod_model(pod_basis, s, max_val=max_val, n_modes=n_modes,
               file_name='my_pod_model.npz')
```

2. 加载模型：
```python
# 加载保存的模型
pod_basis, s, mean_field, max_val, n_modes = load_pod_model('my_pod_model.npz')
```

3. 使用模型预测：
```python
# 设置预测参数
test_params = {
    'viscosity': 1.5e-5,
    'velocity': 0.5,
    'temperature': 350
}
test_time = 1.0

# 进行预测
predicted_field = predict_with_pod(test_params, test_time, pod_basis, 
                                 max_val=max_val, n_modes=n_modes)
```

### 参数调整
1. LHS采样参数：
   ```python
   n_params = 10      # 参数个数
   n_samples = 1000   # 采样点数量
   ```

2. POD能量阈值：
   ```python
   energy_threshold = 0.9999  # 可在create_pod_model调用时修改
   ```

## 注意事项
1. 确保输入数据格式正确（CSV文件，从第4列开始为数值数据）
2. 检查文件路径和权限
3. 留意程序运行过程中的提示信息
4. 确保模型保存目录存在并可写
5. 预测时使用与训练时相同的参数范围

## 错误处理
程序包含完整的错误处理机制，常见错误包括：
- 文件不存在或无法访问
- 数据格式不正确
- 内存不足
- 文件保存失败
- 模型加载错误
- 预测参数范围不当

遇到错误时，程序会提供详细的错误信息以协助诊断和解决问题。 