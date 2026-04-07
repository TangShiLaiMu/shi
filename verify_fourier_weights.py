#!/usr/bin/env python3
"""
验证Fourier权重配置是否正确
"""
import sys
sys.path.insert(0, r'c:\Users\Administrator\Desktop\ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🔍 验证Fourier权重配置")
print("="*80)
print()

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 检查loss函数
print("📊 检查Loss函数配置:")
print(f"   Loss类型: {type(model.model.loss).__name__}")

if hasattr(model.model.loss, 'ft_xy_weight'):
    print(f"   ✅ ft_xy_weight: {model.model.loss.ft_xy_weight}")
else:
    print(f"   ❌ ft_xy_weight: 未找到")

if hasattr(model.model.loss, 'ft_coef_weight'):
    print(f"   ✅ ft_coef_weight: {model.model.loss.ft_coef_weight}")
else:
    print(f"   ❌ ft_coef_weight: 未找到")

print()

# 检查FTInfer头
print("📊 检查FTInfer头配置:")
ftinfer_head = None
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'FTInfer':
        ftinfer_head = m
        print(f"   找到FTInfer头 (层{i})")
        break

if ftinfer_head:
    if hasattr(ftinfer_head, 'ft_xy_weight'):
        print(f"   ✅ ft_xy_weight: {ftinfer_head.ft_xy_weight}")
    else:
        print(f"   ❌ ft_xy_weight: 未找到")
    
    if hasattr(ftinfer_head, 'ft_coef_weight'):
        print(f"   ✅ ft_coef_weight: {ftinfer_head.ft_coef_weight}")
    else:
        print(f"   ❌ ft_coef_weight: 未找到")
else:
    print("   ❌ 未找到FTInfer头")

print()
print("="*80)
print("📋 预期配置 (results29):")
print("   ft_xy_weight: 25.0")
print("   ft_coef_weight: 1.0")
print("   Fourier占比: 16.6%")
print("="*80)
