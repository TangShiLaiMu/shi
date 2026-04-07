#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试傅里叶系数显示改进
"""

import torch
from ultralytics import YOLO

print("=" * 70)
print("测试傅里叶系数日志改进")
print("=" * 70)

# 创建模型
model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml", task='detect')
model.model.train()

print("\n测试1: Batch Size = 1")
print("-" * 70)
with torch.no_grad():
    dummy_input = torch.randn(1, 3, 640, 640)
    output = model.model(dummy_input)
    print("✅ 完成\n")

print("\n测试2: Batch Size = 2")
print("-" * 70)
with torch.no_grad():
    dummy_input = torch.randn(2, 3, 640, 640)
    output = model.model(dummy_input)
    print("✅ 完成\n")

print("=" * 70)
print("✅ 所有测试完成！")
print("\n说明:")
print("  - '傅里叶系数维度' 显示的是每个样本的系数张量形状")
print("  - 对于 ft_terms=8: 维度应该是 torch.Size([30])")
print("    其中包含: 2个质心坐标 + 28个傅里叶系数 (7组×4)")
print("=" * 70)

