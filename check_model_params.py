#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查模型参数量"""

from ultralytics import YOLO
import torch

def count_parameters(model):
    """统计模型参数"""
    total = 0
    trainable = 0
    module_params = {}
    
    # 统计每个模块的参数
    for name, module in model.model.named_modules():
        if len(list(module.children())) == 0:  # 叶子模块
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                module_name = name.split('.')[0] if '.' in name else name
                if module_name not in module_params:
                    module_params[module_name] = 0
                module_params[module_name] += params
    
    # 统计总参数
    for p in model.model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    
    return total, trainable, module_params

# 加载模型
print("🔄 加载模型...")
print()

try:
    model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml')
    
    print("="*80)
    print("📊 边缘增强模型参数统计")
    print("="*80)
    print()
    
    total, trainable, module_params = count_parameters(model)
    
    print(f"总参数量: {total:,}")
    print(f"可训练参数: {trainable:,}")
    print(f"参数占用内存: {total * 4 / 1024 / 1024:.2f} MB")
    print()
    
    # 对比纯YOLOv8n
    try:
        base_model = YOLO('yolov8n.pt')
        base_total = sum(p.numel() for p in base_model.model.parameters())
        print(f"纯YOLOv8n参数量: {base_total:,}")
        print(f"增加参数量: {total - base_total:,} ({(total - base_total) / base_total * 100:.1f}%)")
    except:
        print("无法加载纯YOLOv8n进行对比")
    
    print()
    print("-"*80)
    print("各模块参数量分布（Top 10）:")
    print("-"*80)
    
    # 排序并显示前10个模块
    sorted_modules = sorted(module_params.items(), key=lambda x: x[1], reverse=True)[:10]
    for i, (name, params) in enumerate(sorted_modules, 1):
        print(f"{i:2d}. {name:30s}: {params:12,} ({params / total * 100:5.2f}%)")
    
    print()
    print("="*80)
    
    # 详细检查GSCNN相关模块
    print("\n🔍 GSCNN相关模块详细分析:")
    print("-"*80)
    
    gscnn_modules = {}
    for name, module in model.model.named_modules():
        if any(keyword in name.lower() for keyword in ['regular_stream', 'shape_stream', 'grad', 'feature_fusion', 'gscnn', 'edge']):
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                gscnn_modules[name] = params
    
    sorted_gscnn = sorted(gscnn_modules.items(), key=lambda x: x[1], reverse=True)
    
    gscnn_total = 0
    for name, params in sorted_gscnn[:20]:  # 显示前20个
        print(f"{name:60s}: {params:12,} ({params / total * 100:5.2f}%)")
        gscnn_total += params
    
    print("-"*80)
    print(f"GSCNN相关模块总参数: {gscnn_total:,} ({gscnn_total / total * 100:.1f}%)")
    print()
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
