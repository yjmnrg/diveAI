import random
import torch
from d2l import torch as d2l
import IPython.display as display
from matplotlib_inline import backend_inline

# 修复 IPython.display 没有 set_matplotlib_formats 的问题
if not hasattr(display, 'set_matplotlib_formats'):
    display.set_matplotlib_formats = backend_inline.set_matplotlib_formats

# 在非交互式环境下，d2l.set_figsize() 可能会报错，我们需要捕获它
def set_figsize(figsize=(3.5, 2.5)):
    try:
        d2l.set_figsize(figsize)
    except Exception:
        d2l.plt.rcParams['figure.figsize'] = figsize

def synthetic_data(w, b, num_samples):
    """
    生成线性回归模型的数据集: y = Xw + b + 噪声
    
    参数:
    w (Tensor): 真实的权重向量 (例如 [2, -3.4])
    b (Float): 真实的偏置 (例如 4.2)
    num_samples (Int): 需要生成的样本总数
    
    返回:
    X (Tensor): 生成的特征矩阵 (形状为 [num_samples, len(w)])
    y (Tensor): 生成的标签列向量 (形状为 [num_samples, 1])
    """
    # 生成特征矩阵 X：从均值为 0，标准差为 1 的正态分布中抽取
    # 形状为 (样本数, 特征数)
    X = torch.normal(0, 1, (num_samples, len(w)))
    
    # 根据线性公式计算真实的标签 y = X * w + b
    # torch.matmul 是矩阵乘法
    y = torch.matmul(X, w) + b 
    
    # 为了模拟真实世界中的观测误差，向标签 y 中添加噪声
    # 噪声服从均值为 0，标准差为 0.01 的正态分布，形状与 y 相同
    y += torch.normal(0, 0.01, y.shape)
    
    # 返回特征矩阵 X 和 调整为列向量形状的标签 y
    return X, y.reshape(-1, 1)

true_w = torch.tensor([2, -3.4])
true_b = 4.2

features, labels = synthetic_data(true_w, true_b, 1000)
print(f'生成的特征和标签:\n {features[:2]}\n {labels[:2]}')

set_figsize()
d2l.plt.scatter(features[:, (1)].detach().numpy(), labels.detach().numpy(), 1);
d2l.plt.show()


def data_iter(batch_size, features, labels):
    """
    生成器函数：用于随机读取小批量数据。
    
    参数:
    batch_size (int): 每个小批量的大小。
    features (Tensor): 特征矩阵。
    labels (Tensor): 标签向量。
    
     yield:
    (features, labels) 的元组，代表一个小批量的数据。
    """
    # 获取样本总数
    num_examples = len(features)
    
    # 创建一个从 0 到 num_examples-1 的索引列表
    indices = list(range(num_examples))
    
    # 将索引列表随机打乱，确保每个 epoch（迭代周期）读取数据的顺序不同
    # 这一步是实现“随机”读取的关键
    random.shuffle(indices)

    # 按照 batch_size 的步长遍历索引
    for i in range(0, num_examples, batch_size):
        # 选取当前批次的索引范围
        # 使用 min(i + batch_size, num_examples) 确保最后一个批次不会越界
        batch_indices = torch.tensor(
            indices[i: min(i + batch_size, num_examples)])
        
        # 使用“高级索引（Advanced Indexing）”从原张量中提取对应的特征和标签
        # yield 关键字将函数转为生成器，每次循环返回一个 batch，并在下次调用时从此处继续
        yield features[batch_indices], labels[batch_indices]



batch_size = 10

for X, y in data_iter(batch_size, features, labels):
    print(f'X: {X}\n y: {y}')
    break

w = torch.normal(0, 0.01, size=(2,1), requires_grad=True)
b = torch.zeros(1, requires_grad=True)

def linreg(X, w, b):  #@save
    """线性回归模型"""
    return torch.matmul(X, w) + b

def squared_loss(y_hat, y):  #@save
    """均方损失"""
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2

def sgd(params, lr, batch_size):  #@save
    """
    小批量随机梯度下降 (SGD) 更新参数。
    
    该函数直接修改输入的参数值（In-place 操作）。
    
    参数:
    params (list): 包含所有需要更新的参数张量 (如 [w, b])。
    lr (float): 学习率 (Learning Rate)，控制更新的步长。
    batch_size (int): 批量大小，用于对总梯度取平均。
    """
    # 更新参数时，不希望 PyTorch 记录这些计算的梯度（避免产生计算图的嵌套）
    with torch.no_grad():
        for param in params:
            # 核心更新公式：新参数 = 旧参数 - 学习率 * 梯度的平均值
            # param.grad 存储了在反向传播中计算出的梯度
            # 除以 batch_size 是因为之前的 loss.sum() 累加了整个批次的梯度
            param -= lr * param.grad / batch_size
            
            # ！！！非常重要！！！
            # 更新完参数后，手动将梯度清零。
            # 否则 PyTorch 默认会累加下一次计算的梯度。
            param.grad.zero_()

lr = 0.03
num_epochs = 30
net = linreg
loss = squared_loss

# --- 训练过程 ---
print("开始训练...")
for epoch in range(num_epochs):
    # 1. 遍历数据集中的每一个小批量 (Mini-batch)
    for X, y in data_iter(batch_size, features, labels):
        # 2. 前向传播：将特征 X 传入模型 net，结合当前参数 w, b 计算预测值
        # 3. 计算损失：比较预测值与真实标签 y 之间的差距 (使用 squared_loss)
        l = loss(net(X, w, b), y)  
        
        # 4. 反向传播：计算损失函数关于模型参数 (w, b) 的梯度
        # 注意：l 的形状是 (batch_size, 1)，backward() 需要作用在标量上，
        # 所以调用 .sum() 将批量损失累加。
        l.sum().backward()
        
        # 5. 参数更新：使用小批量随机梯度下降 (SGD) 更新 w 和 b
        sgd([w, b], lr, batch_size)  

    # 6. 每个 epoch 结束后，评估模型在整个数据集上的表现
    with torch.no_grad():
        # 在计算评估指标时，不需要记录梯度 (no_grad)
        train_l = loss(net(features, w, b), labels)
        
        # 打印当前训练进度
        # float(train_l.mean()) 将平均损失张量转换为 Python 浮点数，方便查看进度
        print(f'Epoch {epoch + 1:2d} | 整个数据集的平均损失: {float(train_l.mean()):.6f}')

print("\n训练完成！")

print(f'w的估计误差: {true_w - w.reshape(true_w.shape)}')
print(f'b的估计误差: {true_b - b}')