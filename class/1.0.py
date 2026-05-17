import torch

x = torch.tensor([[1,2,3,4,5,6],[7,8,9,10,11,12]])
print(f"原始张量    x:\n{x}")
print(f"x 的形状: {x.shape}")

# view 操作会改变张量的维度，但不改变内存中的数据
# 3 * 4 = 12，与原始的 2 * 6 = 12 元素总数一致
x_viewed = x.view(3, 4)
print(f"\n使用 view(3, 4) 变换后的张量:\n{x_viewed}")
print(f"变换后的形状: {x_viewed.shape}")

print(f'变换后的形状23: ',x.view(4,3))
