#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
强制重新构建模型，确保nc=8正确应用
"""

import torch
from ultralytics import YOLO
from pathlib import Path

print("="*80)
print("🔧 强制重新构建模型")
print("="*80)

# 1. 删除可能的缓存
print("\n1. 清理缓存")
cache_patterns = [
    "runs/detect/train*/weights/*.pt",
    "yolov8n.pt",  # 预训练权重
]

# 2. 创建全新模型
print("\n2. 创建全新模型（不使用预训练权重）")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

print(f"   模型类型: {type(model.model)}")

# 3. 验证模型的nc
print("\n3. 验证所有检测头的nc")
for i, m in enumerate(model.model.model):
    if hasattr(m, 'nc'):
        print(f"   层{i} ({m.__class__.__name__}): nc={m.nc}")

# 4. 测试前向传播，检查输出维度
print("\n4. 测试前向传播输出")
model.model.train()
x = torch.randn(2, 3, 640, 640)

with torch.no_grad():
    output = model.model(x)

if isinstance(output, (list, tuple)):
    print(f"   输出类型: list/tuple, 长度={len(output)}")
    for i, out in enumerate(output):
        if isinstance(out, torch.Tensor):
            print(f"   输出{i}: {out.shape}")
            # 计算实际的nc
            channels = out.shape[1]
            inferred_nc = channels - 64  # channels = nc + 4*reg_max = nc + 64
            print(f"      推断的nc: {inferred_nc} (channels={channels} - 64)")
            
            if inferred_nc != 8:
                print(f"      ❌ 错误！nc应该是8，但实际是{inferred_nc}")
            else:
                print(f"      ✅ nc正确")

# 5. 检查损失函数的nc
print("\n5. 检查损失函数初始化")
criterion = model.model.init_criterion()
if hasattr(criterion, 'nc'):
    print(f"   损失函数nc: {criterion.nc}")
    if criterion.nc != 8:
        print(f"   ❌ 损失函数nc错误！应该是8")
    else:
        print(f"   ✅ 损失函数nc正确")

print("\n" + "="*80)
print("诊断完成")
print("="*80)

# 6. 如果一切正常，开始训练
if inferred_nc == 8 and hasattr(criterion, 'nc') and criterion.nc == 8:
    print("\n✅ 模型配置正确，可以开始训练")
    print("\n训练命令:")
    print("yolo detect train \\")
    print("  data=datasets/safe.yaml \\")
    print("  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\")
    print("  batch=4 \\")
    print("  epochs=100 \\")
    print("  device=0 \\")
    print("  pretrained=False \\")  # 不使用预训练权重
    print("  patience=20")
else:
    print("\n❌ 模型配置仍然有问题，需要进一步调试")
    print(f"   模型输出nc: {inferred_nc}")
    print(f"   损失函数nc: {criterion.nc if hasattr(criterion, 'nc') else 'N/A'}")


# -*- coding: utf-8 -*-
"""
强制重新构建模型，确保nc=8正确应用
"""

import torch
from ultralytics import YOLO
from pathlib import Path

print("="*80)
print("🔧 强制重新构建模型")
print("="*80)

# 1. 删除可能的缓存
print("\n1. 清理缓存")
cache_patterns = [
    "runs/detect/train*/weights/*.pt",
    "yolov8n.pt",  # 预训练权重
]

# 2. 创建全新模型
print("\n2. 创建全新模型（不使用预训练权重）")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

print(f"   模型类型: {type(model.model)}")

# 3. 验证模型的nc
print("\n3. 验证所有检测头的nc")
for i, m in enumerate(model.model.model):
    if hasattr(m, 'nc'):
        print(f"   层{i} ({m.__class__.__name__}): nc={m.nc}")

# 4. 测试前向传播，检查输出维度
print("\n4. 测试前向传播输出")
model.model.train()
x = torch.randn(2, 3, 640, 640)

with torch.no_grad():
    output = model.model(x)

if isinstance(output, (list, tuple)):
    print(f"   输出类型: list/tuple, 长度={len(output)}")
    for i, out in enumerate(output):
        if isinstance(out, torch.Tensor):
            print(f"   输出{i}: {out.shape}")
            # 计算实际的nc
            channels = out.shape[1]
            inferred_nc = channels - 64  # channels = nc + 4*reg_max = nc + 64
            print(f"      推断的nc: {inferred_nc} (channels={channels} - 64)")
            
            if inferred_nc != 8:
                print(f"      ❌ 错误！nc应该是8，但实际是{inferred_nc}")
            else:
                print(f"      ✅ nc正确")

# 5. 检查损失函数的nc
print("\n5. 检查损失函数初始化")
criterion = model.model.init_criterion()
if hasattr(criterion, 'nc'):
    print(f"   损失函数nc: {criterion.nc}")
    if criterion.nc != 8:
        print(f"   ❌ 损失函数nc错误！应该是8")
    else:
        print(f"   ✅ 损失函数nc正确")

print("\n" + "="*80)
print("诊断完成")
print("="*80)

# 6. 如果一切正常，开始训练
if inferred_nc == 8 and hasattr(criterion, 'nc') and criterion.nc == 8:
    print("\n✅ 模型配置正确，可以开始训练")
    print("\n训练命令:")
    print("yolo detect train \\")
    print("  data=datasets/safe.yaml \\")
    print("  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\")
    print("  batch=4 \\")
    print("  epochs=100 \\")
    print("  device=0 \\")
    print("  pretrained=False \\")  # 不使用预训练权重
    print("  patience=20")
else:
    print("\n❌ 模型配置仍然有问题，需要进一步调试")
    print(f"   模型输出nc: {inferred_nc}")
    print(f"   损失函数nc: {criterion.nc if hasattr(criterion, 'nc') else 'N/A'}")

