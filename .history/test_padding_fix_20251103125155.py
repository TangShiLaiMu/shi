"""
测试 OptimizedGSCNN_edge 的 padding 修复
"""
import torch
from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge

print("="*80)
print("测试 Padding 修复")
print("="*80)

# 创建模块（和您的配置一样）
module = OptimizedGSCNN_edge(c1=3, c2=16, k=6, s=2)
module.eval()

# 测试输入
x = torch.randn(1, 3, 640, 640)

print(f"\n输入: {x.shape}")

with torch.no_grad():
    output = module(x)

print(f"输出: {output.shape}")
print(f"\n预期输出: (1, 16, 320, 320)")

if output.shape[2] == 320 and output.shape[3] == 320:
    print("✅ Padding修复成功！输出尺寸正确（320x320）")
else:
    print(f"❌ 输出尺寸不正确：{output.shape[2]}x{output.shape[3]}（应该是320x320）")

print("="*80)

