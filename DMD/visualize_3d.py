import pyvista as pv
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

def visualize_3d_scalar_field(data, dims, time_step=0, save_path=None, title="3D Scalar Field", cmap='viridis'):
    """
    可视化三维标量场（如温度、压力）
    
    参数:
    - data: 三维标量场数据 (nx*ny*nz,)
    - dims: 网格尺寸 (nx, ny, nz)
    - time_step: 时间步（用于标题）
    - save_path: 截图保存路径
    - title: 图像标题
    - cmap: 颜色映射
    """
    # 重构为三维数组
    grid_data = data.reshape(dims, order='F')
    
    # 创建结构化网格
    grid = pv.UniformGrid()
    grid.dimensions = np.array(dims) + 1
    grid.spacing = (1, 1, 1)  # 可根据实际网格间距调整
    grid.origin = (0, 0, 0)   # 网格原点
    grid.point_data["values"] = grid_data.flatten(order='F')
    
    # 创建绘图窗口
    plotter = pv.Plotter()
    plotter.add_mesh(grid, cmap=cmap, show_edges=False, scalar_bar_args={'title': "值"})
    plotter.add_title(f"{title}\n时间步: {time_step}")
    plotter.add_axes()
    
    # 保存或显示
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plotter.save_graphic(save_path)
        print(f"三维可视化结果已保存: {save_path}")
    else:
        plotter.show()

def create_3d_animation(field_sequence, dims, time_steps, save_path, title="3D Field Evolution", cmap='viridis'):
    """
    创建三维场演化动画
    
    参数:
    - field_sequence: 场序列 (nt, nx*ny*nz)
    - dims: 网格尺寸 (nx, ny, nz)
    - time_steps: 时间步序列
    - save_path: 动画保存路径
    - title: 动画标题
    - cmap: 颜色映射
    """
    # 创建结构化网格
    grid = pv.UniformGrid()
    grid.dimensions = np.array(dims) + 1
    grid.spacing = (1, 1, 1)
    grid.origin = (0, 0, 0)
    
    # 计算全局色阶范围
    vmin = np.min(field_sequence)
    vmax = np.max(field_sequence)
    
    # 创建绘图窗口
    plotter = pv.Plotter()
    plotter.open_movie(save_path, framerate=10)
    
    # 添加初始场
    initial_data = field_sequence[0].reshape(dims, order='F')
    grid.point_data["values"] = initial_data.flatten(order='F')
    mesh = plotter.add_mesh(
        grid, 
        cmap=cmap, 
        show_edges=False, 
        clim=[vmin, vmax],
        scalar_bar_args={'title': "值"}
    )
    plotter.add_title(title)
    plotter.add_axes()
    
    # 生成动画帧
    plotter.show(auto_close=False)
    for i, field in enumerate(field_sequence):
        # 更新场数据
        grid_data = field.reshape(dims, order='F')
        grid.point_data["values"] = grid_data.flatten(order='F')
        mesh.mesh.point_data["values"] = grid.point_data["values"]
        
        # 更新标题
        plotter.add_title(f"{title}\n时间: {time_steps[i]:.2f}s")
        
        # 写入帧
        plotter.write_frame()
    
    plotter.close()
    print(f"三维动画已保存: {save_path}")

def plot_3d_slices(data, dims, time_step=0, save_path=None, title="3D Slice View"):
    """
    三维切片可视化（XY, XZ, YZ平面）
    
    参数:
    - data: 三维标量场数据 (nx*ny*nz,)
    - dims: 网格尺寸 (nx, ny, nz)
    - time_step: 时间步
    - save_path: 保存路径
    - title: 图像标题
    """
    grid_data = data.reshape(dims, order='F')
    
    # 创建切片位置（中间位置）
    slice_x = dims[0] // 2
    slice_y = dims[1] // 2
    slice_z = dims[2] // 2
    
    # 创建图形
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{title} (t={time_step:.1f}s)", fontsize=16)
    
    # XY平面切片
    im0 = axes[0].imshow(grid_data[:, :, slice_z], cmap='viridis', origin='lower')
    axes[0].set_title(f"XY平面 (z={slice_z})")
    fig.colorbar(im0, ax=axes[0])
    
    # XZ平面切片
    im1 = axes[1].imshow(grid_data[:, slice_y, :], cmap='viridis', origin='lower')
    axes[1].set_title(f"XZ平面 (y={slice_y})")
    fig.colorbar(im1, ax=axes[1])
    
    # YZ平面切片
    im2 = axes[2].imshow(grid_data[slice_x, :, :], cmap='viridis', origin='lower')
    axes[2].set_title(f"YZ平面 (x={slice_x})")
    fig.colorbar(im2, ax=axes[2])
    
    # 保存或显示
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"三维切片图已保存: {save_path}")
    plt.close(fig) 