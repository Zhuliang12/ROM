# import re
# import os

# # 批量处理的txt文件列表
# input_files = [
#     "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/10000.txt",
#     "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/20000.txt",
#     "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/30000.txt",
#     "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/40000.txt",
#     "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/50000.txt",
#     # 可以继续添加更多文件
# ]

# def extract_indices(txt_path):
#     with open(txt_path, encoding='utf-8') as f:
#         lines = f.readlines()
#     line9 = lines[8].strip()  # 第9行
#     pattern = r'T \(K\) @ t=([0-9.]+); V0=([0-9.]+)'
#     matches = re.findall(pattern, line9)
#     # 返回 [(t, V0), ...]，都转为float
#     return [(float(t), float(V0)) for t, V0 in matches]

# def process_files_and_get_indices(input_files):
#     """
#     处理文件列表，提取并比较索引，返回 t_list 和 V0_list
    
#     Args:
#         input_files: 文件路径列表
    
#     Returns:
#         tuple: (t_list, V0_list) 或 (None, None) 如果处理失败
#     """
#     all_indices = []
#     for file in input_files:
#         if os.path.exists(file):
#             indices = extract_indices(file)
#             all_indices.append((file, indices))
#             print(f"{file} 索引数: {len(indices)}")
#         else:
#             print(f"文件不存在: {file}")

#     if all_indices:
#         base_file, base_indices = all_indices[0]
#         # 检查是否全部一致
#         all_same = all(indices == base_indices for _, indices in all_indices[1:])
#         if all_same:
#             print("所有文件的索引完全一致！")
#         else:
#             for file, indices in all_indices[1:]:
#                 if indices != base_indices:
#                     print(f"\n[警告] 文件 {file} 的索引与 {base_file} 不一致！")
#                     set_base = set(base_indices)
#                     set_cur = set(indices)
#                     only_in_base = set_base - set_cur
#                     only_in_cur = set_cur - set_base
#                     if only_in_base:
#                         print(f"  仅在 {base_file} 中的索引: {sorted(only_in_base)}")
#                     if only_in_cur:
#                         print(f"  仅在 {file} 中的索引: {sorted(only_in_cur)}")
#                 # 不再输出一致文件的提示
#         # 统一只输出一次 t_list 和 V0_list
#         t_list = [t for t, V0 in base_indices]
#         V0_list = [V0 for t, V0 in base_indices]
#         print(f"  t_list 长度: {len(t_list)}")
#         print(f"  V0_list 长度: {len(V0_list)}")
        
#         return t_list, V0_list
#     else:
#         print("没有找到有效的文件")
#         return None, None

# if __name__ == "__main__":
#     t_list, V0_list = process_files_and_get_indices(input_files)

#
import numpy as np
import pandas as pd
import glob
import re

def parse_param_list(param_line, power_value):
    # 提取所有 V0=xxx, t=yyy
    pattern = r'V0=([0-9.]+),T \(K\) @ t=([0-9.]+)'
    matches = re.findall(pattern, param_line)
    param_list = []
    for V0, t in matches:
        param_list.append([power_value, float(V0), float(t)])
    return param_list

snapshots = []
snapshot_params = []

# 假设所有csv和txt一一对应
csv_files = glob.glob('heat_sample/POD_WENTAI/双输入参数瞬态数据/csv/*.csv')
txt_files = glob.glob('heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/*.txt')

for csv_file, txt_file in zip(csv_files, txt_files):
    # 提取功率值
    power_matches = re.findall(r'(\d+)', csv_file)
    if power_matches:
        power_value = float(power_matches[-1])
    else:
        raise ValueError(f"文件名中未找到功率数值: {csv_file}")
    # 读取参数顺序
    with open(txt_file, encoding='utf-8') as f:
        lines = f.readlines()
    param_line = lines[8]  # 第9行
    param_list = parse_param_list(param_line, power_value)  # shape: [561, 3]
    # 读取数据
    data = pd.read_csv(csv_file, header=None).values  # shape: [1206, 561]
    # 组装
    snapshots.append(data)
    snapshot_params.extend(param_list)

snapshots = np.hstack(snapshots)  # shape: [1206, 总快照数]
snapshot_params = np.array(snapshot_params)  # shape: [总快照数, 3]

print(snapshots[:5, :5])  # 前5行前5列
print(snapshot_params[:5, :])  # 前5组参数
