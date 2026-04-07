"""
快速测试脚本：验证OptimizedGSCNN_edge的调试输出
"""
import torch
from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge

print("="*80)
print("测试 OptimizedGSCNN_edge 调试模式")
print("="*80)

# 创建模块
module = OptimizedGSCNN_edge(c1=3, c2=64, k=6, s=2)
module.eval()

# 创建测试输入
x = torch.randn(1, 3, 640, 640)

print("\n开始前向传播...")
print("-"*80)

# 前向传播（会打印详细调试信息）
with torch.no_grad():
    output = module(x)

print("-"*80)
print(f"\n最终输出: shape={tuple(output.shape)}")
print(f"输出值域: min={output.min():.4f}, max={output.max():.4f}")
print("\n" + "="*80)
print("如果看到详细的调试日志，说明调试模式已启用！")
print("="*80)

