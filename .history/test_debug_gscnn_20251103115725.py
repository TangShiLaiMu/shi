"""
快速测试脚本：验证OptimizedGSCNN_edge的调试输出和梯度修复
"""
import torch
from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge

print("="*80)
print("测试 OptimizedGSCNN_edge - 梯度修复验证")
print("="*80)

# 创建模块
module = OptimizedGSCNN_edge(c1=3, c2=64, k=6, s=2)
module.train()  # 使用训练模式测试梯度

# 创建测试输入
x = torch.randn(1, 3, 640, 640, requires_grad=True)

print("\n开始前向传播（训练模式）...")
print("-"*80)

# 前向传播（会打印详细调试信息）
output = module(x)

print("-"*80)
print(f"\n最终输出: shape={tuple(output.shape)}")
print(f"输出值域: min={output.min():.4f}, max={output.max():.4f}")

# 测试梯度流
print("\n" + "="*80)
print("测试梯度流...")
print("="*80)

loss = output.sum()
loss.backward()

print(f"输入x的梯度: {x.grad is not None}")
if x.grad is not None:
    print(f"  grad min={x.grad.min():.4f}, max={x.grad.max():.4f}")

# 检查GSCNN参数是否有梯度（应该没有！）
has_grad_count = 0
no_grad_count = 0
for name, param in module.named_parameters():
    if param.grad is not None:
        has_grad_count += 1
    else:
        no_grad_count += 1

print(f"\nGSCNN参数梯度统计:")
print(f"  有梯度的参数: {has_grad_count}")
print(f"  无梯度的参数: {no_grad_count}")
print("\n✅ 期望：GSCNN子模块的参数应该无梯度（因为在no_grad块里）")
print("✅ 期望：主路径conv的参数应该有梯度")

print("\n" + "="*80)
print("如果GSCNN参数无梯度，说明修复成功！")
print("="*80)

