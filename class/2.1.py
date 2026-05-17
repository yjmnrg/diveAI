import torch

x = torch.arange(12, device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
print(x) # tensor([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11], device='cuda:0')

# 日志：打印张量形状和设备信息
print(f"张量形状: {x.shape}, 设备: {x.device}") # 张量形状: torch.Size([12]), 设备: cuda:0
 
print(f"张量元素数量: {x.numel()}") # 张量元素数量: 12

X = x.reshape(2, 6)
print(X)
# tensor([[ 0,  1,  2,  3,  4,  5],
#         [ 6,  7,  8,  9, 10, 11]], device='cuda:0')
print(f"X 形状: {X.shape}, 元素数量: {X.numel()}") # X 形状: torch.Size([2, 6]), 元素数量: 12
print(f"X 元素类型: {X.dtype}") # X 元素类型: torch.int64

X = x.reshape(-1, 3)
print(X)
# tensor([[ 0,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  7,  8],
#         [ 9, 10, 11]], device='cuda:0')
print(f"X 形状: {X.shape}, 元素数量: {X.numel()}") # X 形状: torch.Size([4, 3]), 元素数量: 12
print(f"X 元素类型: {X.dtype}") # X 元素类型: torch.int64

y = torch.zeros((2,3,4),dtype=torch.int32)
print(f"y 形状: {y.shape}, 元素数量: {y.numel()}") # y 形状: torch.Size([2, 3, 4]), 元素数量: 24
print(f"y 元素类型: {y.dtype}") # y 元素类型: torch.int32

x = torch.tensor([1.0,2,3,8,11.2])
y = torch.tensor([2,3,3,7,3.7])
print(f"x 张量: {x}") # x 张量: tensor([ 1.0000,  2.0000,  3.0000,  8.0000, 11.2000])
print(f"y 张量: {y}") # y 张量: tensor([2.0000, 3.0000, 3.0000, 7.0000, 3.7000])
print(f"逐元素相加结果 (x + y): {x + y}") # 逐元素相加结果 (x + y): tensor([ 3.0000,  5.0000,  6.0000, 15.0000, 14.9000])
print(f"逐元素相减结果 (x - y): {x - y}") # 逐元素相减结果 (x - y): tensor([-1.0000, -1.0000,  0.0000,  1.0000,  7.5000])
print(f"逐元素相乘结果 (x * y): {x * y}") # 逐元素相乘结果 (x * y): tensor([ 2.0000,  6.0000,  9.0000, 56.0000, 41.4400])
print(f"逐元素相幂结果 (x ** y): {x ** y}") # 逐元素相幂结果 (x ** y): tensor([1.0000e+00, 8.0000e+00, 2.7000e+01, 2.0972e+06, 7.6227e+03])
print(f"逐元素相除结果 (x / y): {x / y}") # 逐元素相除结果 (x / y): tensor([0.5000, 0.6667, 1.0000, 1.1429, 3.0270])


X = torch.arange(12, dtype=torch.float32).reshape(3,4)
print(f'X 张量: {X}')
# X 张量: tensor([[ 0.,  1.,  2.,  3.],
#         [ 4.,  5.,  6.,  7.],
#         [ 8.,  9., 10., 11.]])

Y = torch.tensor([[1,2,3,5],[4,5,6,7],[7,8,9,10]])
print(f'Y 张量: {Y}')
# Y 张量: tensor([[ 1,  2,  3,  5],
#         [ 4,  5,  6,  7],
#         [ 7,  8,  9, 10]])

print(f'X[-1]: {X[-1]}') # X[-1]: tensor([ 8.,  9., 10., 11.])
print(f'Y[1:3]: {Y[1:3]}')
# Y[1:3]: tensor([[ 4,  5,  6,  7],
#         [ 7,  8,  9, 10]])
print(f"按行拼接结果 (dim=0): {torch.cat((X,Y),dim=0)}")
# 按行拼接结果 (dim=0): tensor([[ 0.,  1.,  2.,  3.],
#         [ 4.,  5.,  6.,  7.],
#         [ 8.,  9., 10., 11.],
#         [ 1.,  2.,  3.,  5.],
#         [ 4.,  5.,  6.,  7.],
#         [ 7.,  8.,  9., 10.]])
print(f"按列拼接结果 (dim=1): {torch.cat((X,Y),dim=1)}")
# 按列拼接结果 (dim=1): tensor([[ 0.,  1.,  2.,  3.,  1.,  2.,  3.,  5.],
#         [ 4.,  5.,  6.,  7.,  4.,  5.,  6.,  7.],
#         [ 8.,  9., 10., 11.,  7.,  8.,  9., 10.]])

print(f'X==Y: {X==Y}')
# X==Y: tensor([[False, False, False, False],
#         [ True,  True,  True,  True],
#         [False, False, False, False]])

print(f"X 元素和: {X.sum()}") # X 元素和: 66.0
print(f"X 元素积: {X.prod()}") # X 元素积: 0.0
print(f"X 元素最大值: {X.max()}") # X 元素最大值: 11.0
print(f"X 元素最小值: {X.min()}") # X 元素最小值: 0.0
print(f"X 元素均值: {X.mean()}") # X 元素均值: 5.5

a = torch.arange(3).reshape(1,3)
print(f'a 张量: {a}') # a 张量: tensor([[0, 1, 2]])
b = torch.arange(2).reshape(2,1)
print(f'b 张量: {b}')
# b 张量: tensor([[0],
#         [1]])

print(f'a+b: {a+b}')
# a+b: tensor([[0, 1, 2],
#         [1, 2, 3]])


A = X.numpy()
B = torch.tensor(A)
print(f'A: {type(A)}')
print(f'B: {type(B)}')
