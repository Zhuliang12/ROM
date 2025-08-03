#!/usr/bin/env python3
# -*- coding: utf-8 -*-

print("开始测试...")

try:
    import numpy as np
    print("numpy 导入成功")
    
    import pandas as pd
    print("pandas 导入成功")
    
    import glob
    print("glob 导入成功")
    
    import re
    print("re 导入成功")
    
    # 检查数据文件
    csv_files = glob.glob('双输入参数瞬态数据/csv/*.csv')
    txt_files = glob.glob('双输入参数瞬态数据/txt/*.txt')
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    print(f"找到 {len(txt_files)} 个TXT文件")
    
    if csv_files and txt_files:
        print("数据文件检查通过")
        
        # 尝试读取一个文件
        try:
            data = pd.read_csv(csv_files[0], header=None).values
            print(f"成功读取CSV文件，数据形状: {data.shape}")
        except Exception as e:
            print(f"读取CSV文件失败: {e}")
            
        # 尝试读取TXT文件
        try:
            with open(txt_files[0], encoding='utf-8') as f:
                lines = f.readlines()
            print(f"成功读取TXT文件，行数: {len(lines)}")
            if len(lines) > 8:
                print(f"第9行内容: {lines[8].strip()}")
        except Exception as e:
            print(f"读取TXT文件失败: {e}")
    else:
        print("未找到数据文件")
        
except Exception as e:
    print(f"测试失败: {e}")
    import traceback
    traceback.print_exc()

print("测试完成") 