#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8-EdgeAware架构可视化
"""

from ultralytics import YOLO
import torch

print("=" * 80)
print("YOLOv8-EdgeAware 架构概览")
print("=" * 80)

# 加载模型
model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml", task='detect')

print("\n📐 模型架构统计：")
print("-" * 80)

# 统计各类层数
layer_stats = {
    'Backbone层': 0,
    'Neck层': 0,
    'Head层': 0,
    '特殊模块': []
}

special_modules = [
    'OptimizedGSCNN_edge',
    'FourierFittingLayer', 
    'EdgeFusion',
    'SPPF',
    'Detect',
    'FTInfer'
]

for i, m in enumerate(model.model.model):
    module_name = m.__class__.__name__
    
    # 统计特殊模块
    if module_name in special_modules:
        layer_stats['特殊模块'].append(f"Layer {i}: {module_name}")
    
    # 统计各部分层数
    if i <= 11:
        layer_stats['Backbone层'] += 1
    elif i <= 23:
        layer_stats['Neck层'] += 1
    else:
        layer_stats['Head层'] += 1

print(f"总层数: {len(model.model.model)}")
print(f"Backbone层数: {layer_stats['Backbone层']}")
print(f"Neck/Head层数: {layer_stats['Neck层'] + layer_stats['Head层']}")
print(f"参数总量: {sum(p.numel() for p in model.model.parameters()):,}")
print(f"可训练参数: {sum(p.numel() for p in model.model.parameters() if p.requires_grad):,}")

print("\n🎯 关键模块：")
print("-" * 80)
for module_info in layer_stats['特殊模块']:
    print(f"  • {module_info}")

print("\n📊 检测头配置：")
print("-" * 80)

# 查找检测头
detect_heads = []
for i, m in enumerate(model.model.model):
    if 'Detect' in m.__class__.__name__ or 'FTInfer' in m.__class__.__name__:
        detect_heads.append((i, m.__class__.__name__, m))

for idx, (layer_idx, name, module) in enumerate(detect_heads, 1):
    print(f"\n检测头 {idx}: Layer {layer_idx} - {name}")
    if hasattr(module, 'nc'):
        print(f"  类别数: {module.nc}")
    if hasattr(module, 'nl'):
        print(f"  检测层数: {module.nl}")
    if hasattr(module, 'stride'):
        print(f"  步长: {module.stride.tolist() if isinstance(module.stride, torch.Tensor) else module.stride}")
    if hasattr(module, 'ft_coef'):
        print(f"  傅里叶系数组数: {module.ft_coef}")
        print(f"  输出维度: {module.ft_length}")

print("\n🔍 边缘感知配置：")
print("-" * 80)

# 查找边缘相关模块
edge_module = model.model.model[0]  # OptimizedGSCNN_edge
if hasattr(edge_module, 'sobel_fourier_processor'):
    processor = edge_module.sobel_fourier_processor
    print(f"处理器: SobelAttentionFourierProcessor")
    print(f"  傅里叶项数 (ft_terms): {processor.ft_terms}")
    print(f"  特征维度: {processor.feature_dim}")
    print(f"  最大采样点: {processor.max_edge_points}")
    print(f"  最小采样点: {processor.min_edge_points}")
    print(f"  目标采样率: {processor.target_sampling_ratio * 100:.1f}%")
    print(f"  自适应采样: {processor.adaptive_sampling}")

print("\n💡 工作流程示例：")
print("-" * 80)
print("""
输入图像 [1, 3, 640, 640]
    ↓
Layer 0: OptimizedGSCNN_edge
    ├─ Sobel边缘检测
    ├─ 注意力权重计算
    ├─ 边缘点采样 (~10,000点)
    ├─ 傅里叶拟合 (30维系数)
    └─ 输出: [1, 16, 319, 319]
    ↓
Layers 1-8: 特征金字塔
    ├─ P3: [1, 64, 80, 80]
    ├─ P4: [1, 128, 40, 40]
    └─ P5: [1, 256, 20, 20]
    ↓
Layer 9: FourierFittingLayer
    └─ 多尺度傅里叶系数
    ↓
Layer 10: EdgeFusion
    └─ 边缘特征融合
    ↓
Layer 11: SPPF
    └─ 空间金字塔池化
    ↓
┌──────────────────┬──────────────────┐
│   标准检测分支     │   FT拟合分支      │
│   (Layers 12-24) │   (Layers 25-35) │
│                  │                  │
│   Layer 24:      │   Layer 35:      │
│   Detect         │   FTInfer        │
│   ├─ P3: 6400点  │   ├─ P3: 6400点  │
│   ├─ P4: 1600点  │   ├─ P4: 1600点  │
│   └─ P5: 400点   │   └─ P5: 400点   │
│                  │                  │
│   输出: 边界框     │   输出: 傅里叶系数  │
└──────────────────┴──────────────────┘
""")

print("=" * 80)
print("✅ 架构分析完成")
print("=" * 80)

