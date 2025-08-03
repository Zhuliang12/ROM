import csv
import os

# 支持批量转换的输入文件列表
input_files = [
    # "heat_sample/POD_WENTAI/稳态温度验证.txt",
    # "heat_sample/POD_WENTAI/稳态磁场验证.txt",
    "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/10000.txt",
    "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/20000.txt",
    "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/30000.txt",
    "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/40000.txt",
    "D:/ROM/heat_sample/POD_WENTAI/双输入参数瞬态数据/txt/50000.txt",
    # 可以继续添加更多文件
]

def convert_txt_to_csv(input_file):
    # 自动生成输出文件名
    base, ext = os.path.splitext(input_file)
    output_file = base + ".csv"

    # 读取文件，跳过前9行
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for i in range(9):
            next(f)
        for line in f:
            line = line.strip()
            if line:
                values = [float(x) for x in line.split(',') if x.strip()]
                if values:
                    data.append(values)

    # 保存为CSV文件
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(data)

    print(f"转换完成！数据已保存到 {output_file}")
    print(f"总行数: {len(data)}")
    if data:
        print(f"每行列数: {len(data[0])}")
        print(f"第一行数据预览: {data[0][:5]}...")

if __name__ == "__main__":
    for file in input_files:
        if os.path.exists(file):
            convert_txt_to_csv(file)
        else:
            print(f"文件不存在: {file}") 