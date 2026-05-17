import os
import pandas as pd
import torch

# 获取当前脚本所在目录的绝对路径
script_dir = os.path.dirname(os.path.abspath(__file__))
# 数据目录相对于脚本目录在上一级的 data 文件夹中
data_dir = os.path.join(script_dir, '..', 'data')

os.makedirs(data_dir, exist_ok=True)
print(f"正在创建数据目录: {os.path.abspath(data_dir)}")

data_file = os.path.join(data_dir, 'house_tiny.csv')
print(f"正在写入数据文件: {os.path.abspath(data_file)}")

with open(data_file, 'w') as f:
    f.write('NumRooms,Alley,Price\n')  # 列名
    f.write('NA,Pave,127500\n')  # 每行表示一个数据样本
    f.write('2,NA,106000\n')
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')

print("数据文件写入完成。")

data = pd.read_csv(data_file)

print(f'data:\n {data}')
#    NumRooms Alley   Price
# 0       NaN  Pave  127500
# 1       2.0   NaN  106000
# 2       4.0   NaN  178100
# 3       NaN   NaN  140000

inputs, outputs = data.iloc[:, 0:2], data.iloc[:, 2]
# 在计算均值时需要显式指定 numeric_only=True，以避免处理非数值列（如 Alley）时报错
inputs = inputs.fillna(inputs.mean(numeric_only=True))
print(f'填充缺失值后的inputs:\n {inputs}')
#    NumRooms Alley
# 0       3.0  Pave
# 1       2.0   NaN
# 2       4.0   NaN
# 3       3.0   NaN

# 使用 get_dummies 对离散列进行独热编码，显式包含缺失值 (NaN)，并指定输出类型为整数 (1/0)
inputs = pd.get_dummies(inputs, dummy_na=True, dtype=int)
print(f'独热编码后的inputs:\n {inputs}')
# 0       3.0           1          0
# 1       2.0           0          1
# 2       4.0           0          1
# 3       3.0           0          1

x = torch.tensor(inputs.to_numpy(dtype=float32))
print(f'x 张量: {x}')