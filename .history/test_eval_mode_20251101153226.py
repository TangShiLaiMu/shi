#!/usr/bin/env python3
"""
测试EdgeAware模型在eval模式下的输出
如果eval模式正常，说明问题在GSCNN边缘处理
"""
import torch
from ultralytics import YOLO

print("="*80)
print("测试EdgeAware模型 - 训练模式 vs Eval模式")
print("="*80)

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

# 测试1: 训练模式
print("\n[训练模式] - GSCNN边缘处理启用")
print("-"*80)
model.model.train()
with torch.no_grad():
    output_train = model.model._predict_once(x)

for i, o in enumerate(output_train):
    print(f"Layer {i}: min={o.min().item():.3f}, max={o.max().item():.3f}, "
          f"mean={o.mean().item():.3f}, std={o.std().item():.3f}")

# 测试2: Eval模式
print("\n[Eval模式] - GSCNN边缘处理禁用")
print("-"*80)
model.model.eval()
with torch.no_grad():
    output_eval = model.model._predict_once(x)

for i, o in enumerate(output_eval):
    print(f"Layer {i}: min={o.min().item():.3f}, max={o.max().item():.3f}, "
          f"mean={o.mean().item():.3f}, std={o.std().item():.3f}")

# 对比
print("\n" + "="*80)
print("诊断结论")
print("="*80)

train_range = sum([o.max().item() - o.min().item() for o in output_train]) / len(output_train)
eval_range = sum([o.max().item() - o.min().item() for o in output_eval]) / len(output_eval)

print(f"\n训练模式平均范围: {train_range:.3f}")
print(f"Eval模式平均范围: {eval_range:.3f}")

if eval_range > train_range * 1.5:
    print("\n✅ Eval模式输出范围明显更大！")
    print("   问题确定在GSCNN边缘处理流程")
    print("\n建议:")
    print("  1. 检查OptimizedGSCNN_edge中的feature_fusion")
    print("  2. 检查SobelAttentionFourierProcessor的输出归一化")
    print("  3. 考虑在GSCNN输出后添加scale恢复层")
else:
    print("\n⚠️  Eval和训练模式输出范围相似")
    print("   问题可能在于:")
    print("  1. 模型整体的权重初始化")
    print("  2. BatchNorm的统计量")
    print("  3. Detect头的初始化")


"""
测试EdgeAware模型在eval模式下的输出
如果eval模式正常，说明问题在GSCNN边缘处理
"""
import torch
from ultralytics import YOLO

print("="*80)
print("测试EdgeAware模型 - 训练模式 vs Eval模式")
print("="*80)

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

# 测试1: 训练模式
print("\n[训练模式] - GSCNN边缘处理启用")
print("-"*80)
model.model.train()
with torch.no_grad():
    output_train = model.model._predict_once(x)

for i, o in enumerate(output_train):
    print(f"Layer {i}: min={o.min().item():.3f}, max={o.max().item():.3f}, "
          f"mean={o.mean().item():.3f}, std={o.std().item():.3f}")

# 测试2: Eval模式
print("\n[Eval模式] - GSCNN边缘处理禁用")
print("-"*80)
model.model.eval()
with torch.no_grad():
    output_eval = model.model._predict_once(x)

for i, o in enumerate(output_eval):
    print(f"Layer {i}: min={o.min().item():.3f}, max={o.max().item():.3f}, "
          f"mean={o.mean().item():.3f}, std={o.std().item():.3f}")

# 对比
print("\n" + "="*80)
print("诊断结论")
print("="*80)

train_range = sum([o.max().item() - o.min().item() for o in output_train]) / len(output_train)
eval_range = sum([o.max().item() - o.min().item() for o in output_eval]) / len(output_eval)

print(f"\n训练模式平均范围: {train_range:.3f}")
print(f"Eval模式平均范围: {eval_range:.3f}")

if eval_range > train_range * 1.5:
    print("\n✅ Eval模式输出范围明显更大！")
    print("   问题确定在GSCNN边缘处理流程")
    print("\n建议:")
    print("  1. 检查OptimizedGSCNN_edge中的feature_fusion")
    print("  2. 检查SobelAttentionFourierProcessor的输出归一化")
    print("  3. 考虑在GSCNN输出后添加scale恢复层")
else:
    print("\n⚠️  Eval和训练模式输出范围相似")
    print("   问题可能在于:")
    print("  1. 模型整体的权重初始化")
    print("  2. BatchNorm的统计量")
    print("  3. Detect头的初始化")

