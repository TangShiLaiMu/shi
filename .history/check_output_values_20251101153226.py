#!/usr/bin/env python3
"""
检查EdgeAware模型输出值的范围
"""
import torch
from ultralytics import YOLO

print("="*80)
print("检查EdgeAware模型输出值")
print("="*80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model.model.train()

# 创建假输入
x = torch.randn(2, 3, 640, 640)

# 前向传播
with torch.no_grad():
    output = model.model._predict_once(x)

print(f"\n输出统计:")
for i, o in enumerate(output):
    print(f"\nLayer {i}: shape={o.shape}")
    print(f"  min={o.min().item():.6f}")
    print(f"  max={o.max().item():.6f}")
    print(f"  mean={o.mean().item():.6f}")
    print(f"  std={o.std().item():.6f}")
    print(f"  has_nan={torch.isnan(o).any().item()}")
    print(f"  has_inf={torch.isinf(o).any().item()}")
    
    # 检查是否有极端值
    if o.abs().max() > 1000:
        print(f"  ⚠️ 警告：检测到极端值！")
    if torch.isnan(o).any() or torch.isinf(o).any():
        print(f"  ❌ 错误：检测到NaN或Inf！")

print("\n" + "="*80)

# 对比标准YOLOv8n
print("\n对比标准YOLOv8n:")
print("-"*80)

model_std = YOLO('yolov8n.yaml', task='detect')
model_std.model.train()

with torch.no_grad():
    output_std = model_std.model._predict_once(x)

print(f"\n标准模型输出统计:")
for i, o in enumerate(output_std):
    print(f"\nLayer {i}: shape={o.shape}")
    print(f"  min={o.min().item():.6f}")
    print(f"  max={o.max().item():.6f}")
    print(f"  mean={o.mean().item():.6f}")

print("\n" + "="*80)


"""
检查EdgeAware模型输出值的范围
"""
import torch
from ultralytics import YOLO

print("="*80)
print("检查EdgeAware模型输出值")
print("="*80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model.model.train()

# 创建假输入
x = torch.randn(2, 3, 640, 640)

# 前向传播
with torch.no_grad():
    output = model.model._predict_once(x)

print(f"\n输出统计:")
for i, o in enumerate(output):
    print(f"\nLayer {i}: shape={o.shape}")
    print(f"  min={o.min().item():.6f}")
    print(f"  max={o.max().item():.6f}")
    print(f"  mean={o.mean().item():.6f}")
    print(f"  std={o.std().item():.6f}")
    print(f"  has_nan={torch.isnan(o).any().item()}")
    print(f"  has_inf={torch.isinf(o).any().item()}")
    
    # 检查是否有极端值
    if o.abs().max() > 1000:
        print(f"  ⚠️ 警告：检测到极端值！")
    if torch.isnan(o).any() or torch.isinf(o).any():
        print(f"  ❌ 错误：检测到NaN或Inf！")

print("\n" + "="*80)

# 对比标准YOLOv8n
print("\n对比标准YOLOv8n:")
print("-"*80)

model_std = YOLO('yolov8n.yaml', task='detect')
model_std.model.train()

with torch.no_grad():
    output_std = model_std.model._predict_once(x)

print(f"\n标准模型输出统计:")
for i, o in enumerate(output_std):
    print(f"\nLayer {i}: shape={o.shape}")
    print(f"  min={o.min().item():.6f}")
    print(f"  max={o.max().item():.6f}")
    print(f"  mean={o.mean().item():.6f}")

print("\n" + "="*80)

