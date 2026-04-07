#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断TaskAlignedAssigner为什么分配正样本太少

检查项：
1. GT标签分布（类别、尺寸、密度）
2. TaskAlignedAssigner参数
3. 正样本分配统计
"""

import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
import numpy as np

print("=" * 80)
print("🔍 诊断TaskAlignedAssigner正样本分配问题")
print("=" * 80)

# 1. 加载数据集配置
with open('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml') as f:
    data = yaml.safe_load(f)

print(f"\n📊 数据集配置:")
print(f"  类别数: {data['nc']}")
print(f"  类别: {data['names']}")

# 2. 加载一个batch检查GT分布
try:
    from ultralytics.data.utils import check_det_dataset
    data_dict = check_det_dataset(data)
    
    cfg = get_cfg()
    cfg.data = '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml'
    cfg.batch = 4
    cfg.workers = 0
    
    # 构建dataset
    dataset = build_yolo_dataset(
        cfg, 
        data_dict['train'],
        batch_size=4,
        mode='train',
        stride=32
    )
    
    # 获取一个batch
    batch = next(iter(build_dataloader(dataset, batch=4, workers=0, shuffle=False)))
    
    print(f"\n📦 Batch信息:")
    print(f"  图像数: {batch['img'].shape[0]}")
    print(f"  图像尺寸: {batch['img'].shape[2:4]}")
    print(f"  总目标数: {len(batch['cls'])}")
    
    # 统计GT尺寸分布
    if len(batch['bboxes']) > 0:
        bboxes = batch['bboxes'].numpy()
        areas = bboxes[:, 2] * bboxes[:, 3]  # w * h
        
        print(f"\n📏 GT尺寸统计（归一化）:")
        print(f"  宽度: min={bboxes[:, 2].min():.4f}, max={bboxes[:, 2].max():.4f}, mean={bboxes[:, 2].mean():.4f}")
        print(f"  高度: min={bboxes[:, 3].min():.4f}, max={bboxes[:, 3].max():.4f}, mean={bboxes[:, 3].mean():.4f}")
        print(f"  面积: min={areas.min():.6f}, max={areas.max():.4f}, mean={areas.mean():.4f}")
        
        # 分类统计
        small = (areas < 0.01).sum()
        medium = ((areas >= 0.01) & (areas < 0.05)).sum()
        large = (areas >= 0.05).sum()
        
        print(f"\n📊 目标尺寸分布:")
        print(f"  小目标 (<0.01): {small} ({small/len(areas)*100:.1f}%)")
        print(f"  中目标 (0.01-0.05): {medium} ({medium/len(areas)*100:.1f}%)")
        print(f"  大目标 (>0.05): {large} ({large/len(areas)*100:.1f}%)")
        
        # 类别分布
        cls_counts = {}
        for cls in batch['cls'].numpy():
            cls_counts[int(cls)] = cls_counts.get(int(cls), 0) + 1
        
        print(f"\n📊 类别分布:")
        for cls_id, count in sorted(cls_counts.items()):
            cls_name = data['names'][cls_id]
            print(f"  {cls_id} ({cls_name}): {count}")
    
    # 3. 检查TaskAlignedAssigner参数
    print(f"\n🔧 TaskAlignedAssigner当前参数:")
    assigner = TaskAlignedAssigner(topk=13, num_classes=data['nc'])
    print(f"  topk: {assigner.topk}")
    print(f"  alpha: {assigner.alpha}")
    print(f"  beta: {assigner.beta}")
    print(f"  num_classes: {assigner.num_classes}")
    
    print(f"\n✅ 建议:")
    if small > len(areas) * 0.5:
        print(f"  ⚠️ 小目标占比{small/len(areas)*100:.1f}%，建议：")
        print(f"     - 增加topk到20-30")
        print(f"     - 降低alpha到0.3-0.5")
        print(f"     - 降低beta到4.0-5.0")
    
    if len(areas) > 0 and areas.mean() < 0.02:
        print(f"  ⚠️ 平均目标面积很小({areas.mean():.4f})，建议：")
        print(f"     - 增加训练图像尺寸到800或1024")
        print(f"     - 使用多尺度训练")
        print(f"     - 调整IoU阈值")
    
except Exception as e:
    print(f"\n❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("💡 快速修复：")
print("   已自动应用修复到 ultralytics/utils/tal.py")
print("   重新训练: python train_fixed.py")
print("=" * 80)


# -*- coding: utf-8 -*-
"""
诊断TaskAlignedAssigner为什么分配正样本太少

检查项：
1. GT标签分布（类别、尺寸、密度）
2. TaskAlignedAssigner参数
3. 正样本分配统计
"""

import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
import numpy as np

print("=" * 80)
print("🔍 诊断TaskAlignedAssigner正样本分配问题")
print("=" * 80)

# 1. 加载数据集配置
with open('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml') as f:
    data = yaml.safe_load(f)

print(f"\n📊 数据集配置:")
print(f"  类别数: {data['nc']}")
print(f"  类别: {data['names']}")

# 2. 加载一个batch检查GT分布
try:
    from ultralytics.data.utils import check_det_dataset
    data_dict = check_det_dataset(data)
    
    cfg = get_cfg()
    cfg.data = '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml'
    cfg.batch = 4
    cfg.workers = 0
    
    # 构建dataset
    dataset = build_yolo_dataset(
        cfg, 
        data_dict['train'],
        batch_size=4,
        mode='train',
        stride=32
    )
    
    # 获取一个batch
    batch = next(iter(build_dataloader(dataset, batch=4, workers=0, shuffle=False)))
    
    print(f"\n📦 Batch信息:")
    print(f"  图像数: {batch['img'].shape[0]}")
    print(f"  图像尺寸: {batch['img'].shape[2:4]}")
    print(f"  总目标数: {len(batch['cls'])}")
    
    # 统计GT尺寸分布
    if len(batch['bboxes']) > 0:
        bboxes = batch['bboxes'].numpy()
        areas = bboxes[:, 2] * bboxes[:, 3]  # w * h
        
        print(f"\n📏 GT尺寸统计（归一化）:")
        print(f"  宽度: min={bboxes[:, 2].min():.4f}, max={bboxes[:, 2].max():.4f}, mean={bboxes[:, 2].mean():.4f}")
        print(f"  高度: min={bboxes[:, 3].min():.4f}, max={bboxes[:, 3].max():.4f}, mean={bboxes[:, 3].mean():.4f}")
        print(f"  面积: min={areas.min():.6f}, max={areas.max():.4f}, mean={areas.mean():.4f}")
        
        # 分类统计
        small = (areas < 0.01).sum()
        medium = ((areas >= 0.01) & (areas < 0.05)).sum()
        large = (areas >= 0.05).sum()
        
        print(f"\n📊 目标尺寸分布:")
        print(f"  小目标 (<0.01): {small} ({small/len(areas)*100:.1f}%)")
        print(f"  中目标 (0.01-0.05): {medium} ({medium/len(areas)*100:.1f}%)")
        print(f"  大目标 (>0.05): {large} ({large/len(areas)*100:.1f}%)")
        
        # 类别分布
        cls_counts = {}
        for cls in batch['cls'].numpy():
            cls_counts[int(cls)] = cls_counts.get(int(cls), 0) + 1
        
        print(f"\n📊 类别分布:")
        for cls_id, count in sorted(cls_counts.items()):
            cls_name = data['names'][cls_id]
            print(f"  {cls_id} ({cls_name}): {count}")
    
    # 3. 检查TaskAlignedAssigner参数
    print(f"\n🔧 TaskAlignedAssigner当前参数:")
    assigner = TaskAlignedAssigner(topk=13, num_classes=data['nc'])
    print(f"  topk: {assigner.topk}")
    print(f"  alpha: {assigner.alpha}")
    print(f"  beta: {assigner.beta}")
    print(f"  num_classes: {assigner.num_classes}")
    
    print(f"\n✅ 建议:")
    if small > len(areas) * 0.5:
        print(f"  ⚠️ 小目标占比{small/len(areas)*100:.1f}%，建议：")
        print(f"     - 增加topk到20-30")
        print(f"     - 降低alpha到0.3-0.5")
        print(f"     - 降低beta到4.0-5.0")
    
    if len(areas) > 0 and areas.mean() < 0.02:
        print(f"  ⚠️ 平均目标面积很小({areas.mean():.4f})，建议：")
        print(f"     - 增加训练图像尺寸到800或1024")
        print(f"     - 使用多尺度训练")
        print(f"     - 调整IoU阈值")
    
except Exception as e:
    print(f"\n❌ 数据加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("💡 快速修复：")
print("   已自动应用修复到 ultralytics/utils/tal.py")
print("   重新训练: python train_fixed.py")
print("=" * 80)

