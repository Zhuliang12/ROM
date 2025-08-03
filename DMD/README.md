 // ... 现有内容 ...

## 三维可视化功能

### 新增功能
1. **三维场可视化**：支持三维标量场（如温度、压力）的可视化
2. **三维切片视图**：同时展示XY、XZ、YZ平面的切片
3. **三维场演化动画**：生成三维场随时间变化的动画

### 使用要求
```bash
pip install pyvista imageio-ffmpeg matplotlib
```

### 使用示例
```bash
# 使用模拟数据
python demo.py --3d --dims 50,50,50

# 使用真实数据
python demo.py --real-data path/to/3d_data.h5 --format hdf5 --3d --dims 100,100,50
```

### 命令行参数
| 参数 | 描述 | 示例 |
|------|------|------|
| `--3d` | 启用三维模式 | `--3d` |
| `--dims` | 指定网格尺寸 (nx,ny,nz) | `--dims 50,50,50` |
| `--real-data` | 真实数据文件路径 | `--real-data data/3d_field.h5` |
| `--format` | 数据格式 (csv/hdf5/numpy) | `--format hdf5` |

### 输出文件
1. `result/3d_final_state.svg`：最终时间步的三维可视化
2. `result/3d_slices.png`：三维切片视图
3. `animation/3d_prediction.mp4`：三维场演化动画

// ... 现有内容 ...