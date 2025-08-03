# 真实数据使用说明

## 概述

DMD代码现在支持使用真实数据进行分析，支持多种数据格式输入。本文档详细说明如何准备和使用真实数据。

## 支持的数据格式

### 1. CSV格式（推荐）

**文件结构**：
```csv
x,y,u1,u2,u3,...,v1,v2,v3,...,t
0.0,0.0,1.2,1.3,1.4,...,0.1,0.2,0.3,...,0.0
0.1,0.0,1.3,1.4,1.5,...,0.2,0.3,0.4,...,0.1
...
```

**列说明**：
- `x, y`: 空间坐标（可选）
- `u1, u2, ...`: u分量在不同时间步的值
- `v1, v2, ...`: v分量在不同时间步的值
- `t`: 时间坐标

**使用示例**：
```bash
python demo.py --real-data data/flow_data.csv --format csv --adaptive
```

### 2. HDF5格式

**文件结构**：
```python
# 形状: (时间步数, 空间点数, 物理量数)
data.shape = (100, 4800, 2)  # 100个时间步，4800个空间点，2个物理量(u,v)
```

**使用示例**：
```bash
python demo.py --real-data data/flow_data.h5 --format hdf5 --adaptive
```

### 3. NumPy格式

**文件结构**：
```python
# 形状: (空间点数*物理量数, 时间步数)
snapshots.shape = (9600, 100)  # 9600个空间点*物理量，100个时间步
```

**使用示例**：
```bash
python demo.py --real-data data/flow_data.npz --format numpy --adaptive
```

## 数据准备指南

### 1. 数据格式要求

**快照矩阵格式**：
```python
snapshots.shape = (2*空间点数, 时间步数)
# 其中：
# - 前一半行是u分量
# - 后一半行是v分量
# - 每列是一个时间步
```

### 2. 数据预处理

**自动预处理**：
- 去除均值
- 归一化到[0,1]范围
- 数据验证（检查NaN和无穷大值）

**手动预处理**（如果需要）：
```python
from data_loader import RealDataLoader

loader = RealDataLoader()
snapshots, metadata = loader.load_csv_data('your_data.csv')
processed_snapshots, preprocessing_info = loader.preprocess_data(snapshots)
```

### 3. 数据验证

**验证规则**：
- 数据必须是numpy数组
- 必须是2维数组
- 空间维度必须是偶数（u和v分量）
- 不能包含NaN或无穷大值

## 使用示例

### 示例1：CSV数据

**准备数据文件** `flow_data.csv`：
```csv
x,y,u1,u2,u3,v1,v2,v3,t
0,0,1.2,1.3,1.4,0.1,0.2,0.3,0.0
1,0,1.3,1.4,1.5,0.2,0.3,0.4,0.1
2,0,1.4,1.5,1.6,0.3,0.4,0.5,0.2
...
```

**运行分析**：
```bash
python demo.py --real-data flow_data.csv --format csv --adaptive --dt 0.1
```

### 示例2：HDF5数据

**准备数据文件** `flow_data.h5`：
```python
import h5py
import numpy as np

# 创建示例数据
nt, nx, nvars = 100, 80, 2
data = np.random.rand(nt, nx*nx, nvars)

with h5py.File('flow_data.h5', 'w') as f:
    f.create_dataset('data', data=data)
    f.attrs['nx'] = nx
    f.attrs['ny'] = nx
    f.attrs['nt'] = nt
    f.attrs['dt'] = 0.1
```

**运行分析**：
```bash
python demo.py --real-data flow_data.h5 --format hdf5 --adaptive
```

### 示例3：NumPy数据

**准备数据文件** `flow_data.npz`：
```python
import numpy as np

# 创建示例数据
nx, ny, nt = 80, 60, 100
u_data = np.random.rand(nx*ny, nt)
v_data = np.random.rand(nx*ny, nt)
snapshots = np.vstack((u_data, v_data))

np.savez('flow_data.npz', 
         snapshots=snapshots,
         nx=nx, ny=ny, nt=nt, dt=0.1)
```

**运行分析**：
```bash
python demo.py --real-data flow_data.npz --format numpy --adaptive
```

## 命令行参数

### 基本参数
- `--real-data <文件路径>`: 指定真实数据文件路径
- `--format <格式>`: 指定数据格式 (csv/hdf5/numpy)
- `--dt <时间步长>`: 指定时间步长（默认0.1）

### DMD算法参数
- `--adaptive`: 使用自适应DMD（推荐）
- `--traditional`: 使用传统DMD

### 预测参数
- `--predict-steps <步数>`: 预测步数（默认50）

## 输出结果

### 1. 结果文件
- `adaptive_dmd_results.json`: 模态选择结果
- `mode_selection_analysis.png`: 模态选择分析图
- `dmd_demo_results.png`: 完整分析结果图
- `dmd_prediction.gif`: 预测动画

### 2. 模型文件
- `adaptive_dmd_model.npz`: 自适应DMD模型参数
- `adaptive_dmd_info.txt`: 模型信息

## 常见问题

### Q1: 数据格式不匹配
**A**: 确保数据形状为 `(2*空间点数, 时间步数)`，前一半是u分量，后一半是v分量。

### Q2: 数据验证失败
**A**: 检查数据是否包含NaN或无穷大值，确保数据类型为数值型。

### Q3: 网格尺寸推断错误
**A**: 程序会自动推断网格尺寸，如果推断错误，可以手动指定。

### Q4: 内存不足
**A**: 对于大型数据集，考虑：
- 减少时间步数
- 降低空间分辨率
- 使用数据采样

## 高级用法

### 1. 自定义数据加载
```python
from data_loader import RealDataLoader

loader = RealDataLoader()
snapshots, metadata = loader.load_csv_data(
    'data.csv',
    u_cols=['u1', 'u2', 'u3'],
    v_cols=['v1', 'v2', 'v3'],
    time_cols=['t']
)
```

### 2. 多文件加载
```python
snapshots, metadata = loader.load_multiple_files(
    'data/*.csv',
    data_format='csv'
)
```

### 3. 数据预处理
```python
processed_snapshots, preprocessing_info = loader.preprocess_data(
    snapshots,
    normalize=True,
    remove_mean=True
)
```

## 性能优化建议

1. **数据压缩**: 使用HDF5格式可以显著减少文件大小
2. **内存管理**: 对于大型数据集，考虑分批处理
3. **并行计算**: 自适应DMD支持多进程交叉验证
4. **数据采样**: 对于长时间序列，可以适当采样减少计算量

## 技术支持

如果遇到问题，请检查：
1. 数据格式是否符合要求
2. 文件路径是否正确
3. 数据是否包含无效值
4. 内存是否充足

更多帮助请参考代码注释和示例文件。 

## 三维数据使用说明

要使用三维数据运行DMD，请按照以下步骤操作：

1. 准备数据：确保数据文件包含三维场数据，数据排列为一维数组（按列优先顺序），每个快照是 `(nx*ny*nz)` 长度的向量。如果有多个物理量，则每个快照的长度为 `(物理量数 * nx*ny*nz)`。

2. 运行命令：
   ```bash
   python demo.py --real-data /path/to/your_data.h5 --format hdf5 --3d --dims 50,50,50
   ```
   其中：
   - `--real-data`：指定数据文件路径
   - `--format`：数据格式（csv, hdf5, numpy）
   - `--3d`：启用三维模式
   - `--dims`：指定网格尺寸，三个整数用逗号分隔（例如：50,50,50）

3. 输出：
   - 三维可视化结果（静态图和动画）将保存在 `result` 目录中。
   - 如果安装了 `pyvista`，将生成交互式三维渲染图和动画。

注意：三维数据加载要求数据文件中的快照矩阵形状为 `(空间点数, 时间步数)`，其中空间点数 = nx * ny * nz（单物理量）或 物理量数 * nx * ny * nz（多物理量）。 