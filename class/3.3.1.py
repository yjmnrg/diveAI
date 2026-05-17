import numpy as np
import torch
from torch.utils import data
from d2l import torch as d2l
from torch import nn # nn 是 Neural Network 的缩写，包含大量定义好的层、损失函数等

# 1. 生成真实数据集
true_w = torch.tensor([2, -3.4])
true_b = 4.2
features, labels = d2l.synthetic_data(true_w, true_b, 1000)

# 2. 读取数据集：使用 PyTorch 的 DataLoader 高效读取数据
def load_array(data_arrays, batch_size, is_train=True):  #@save
    """构造一个PyTorch数据迭代器"""
    # TensorDataset 把特征和标签封装在一起
    dataset = data.TensorDataset(*data_arrays)
    # DataLoader 负责打乱数据并按批量读取
    return data.DataLoader(dataset, batch_size, shuffle=is_train)

batch_size = 10
data_iter = load_array((features, labels), batch_size)

# 测试一下读取第一个小批量数据
print(f"第一个 Batch:\n{next(iter(data_iter))}")

# 3. 定义模型
# nn.Sequential 是一个容器，可以按顺序堆叠多个层
# nn.Linear(2, 1) 定义一个线性层：输入维度 2，输出维度 1
net = nn.Sequential(nn.Linear(2, 1))

# 4. 初始化模型参数
# 访问第 0 层并初始化权重 w 为均值 0，标准差 0.01 的正态分布
net[0].weight.data.normal_(0, 0.01)
# 访问第 0 层并初始化偏置 b 为 0
net[0].bias.data.fill_(0)

# 5. 定义损失函数：均方误差损失 (MSE)
loss = nn.MSELoss()

# 6. 定义优化算法：小批量随机梯度下降 (SGD)
# 传入模型参数和学习率
trainer = torch.optim.SGD(net.parameters(), lr=0.03)

# 7. 训练循环
num_epochs = 3
print("\n开始训练 (简洁实现)...")
for epoch in range(num_epochs):
    for X, y in data_iter:
        # a. 计算损失：前向传播并在 loss 函数中计算差距
        l = loss(net(X), y)
        
        # b. 梯度清零：清除上一批次的残余梯度
        trainer.zero_grad()
        
        # c. 反向传播：计算梯度
        l.backward()
        
        # d. 更新参数：由优化器执行参数修改
        trainer.step()
        
    # 每个 epoch 评估一次整体损失
    l = loss(net(features), labels)
    print(f'epoch {epoch + 1}, loss {l:f}')

# 8. 验证误差
w = net[0].weight.data
print('\nw的估计误差：', true_w - w.reshape(true_w.shape))
b = net[0].bias.data
print('b的估计误差：', true_b - b)
