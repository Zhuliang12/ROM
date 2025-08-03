import numpy as np
import h5py
import sys

def convert_2d_to_3d(input_path, output_path, dims, data_format='hdf5'):
    """
    将二维数据转换为三维格式
    
    参数:
    - input_path: 输入文件路径
    - output_path: 输出文件路径
    - dims: 三维网格尺寸 (nx, ny, nz)
    - data_format: 输出格式 (hdf5/csv/numpy)
    """
    print(f"转换数据: {input_path} -> {output_path}")
    
    # 加载原始数据
    data = np.load(input_path)
    nx, ny, nz = dims
    spatial_points = nx * ny * nz
    
    # 验证数据尺寸
    if data.shape[0] != spatial_points:
        print(f"错误: 数据点数 ({data.shape[0]}) 与网格尺寸 ({spatial_points}) 不匹配")
        return
    
    # 转换为三维格式
    if data_format == 'hdf5':
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('snapshots', data=data)
            f.create_dataset('dims', data=np.array(dims))
    elif data_format == 'numpy':
        np.save(output_path, data)
    elif data_format == 'csv':
        # 生成坐标网格
        x = np.arange(nx)
        y = np.arange(ny)
        z = np.arange(nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 展平坐标和数据
        coords = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
        full_data = np.hstack([coords, data])
        
        # 保存为CSV
        np.savetxt(output_path, full_data, delimiter=',', 
                  header='x,y,z,value', comments='')
    else:
        print(f"不支持的格式: {data_format}")
        return
    
    print(f"转换完成! 输出格式: {data_format}")

if __name__ == '__main__':
    if len(sys.argv) < 5:
        print("用法: python convert_to_3d_format.py <输入文件> <输出文件> <nx> <ny> <nz> [格式=hdf5]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    dims = tuple(map(int, sys.argv[3:6]))
    format = sys.argv[6] if len(sys.argv) > 6 else 'hdf5'
    
    convert_2d_to_3d(input_file, output_file, dims, format) 