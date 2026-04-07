#!/usr/bin/env python3
"""
诊断脚本：为什么Fourier loss占比这么低？

问题：即使权重提高100倍，Fourier loss占比仍然只有0.5%
可能原因：
  1. fourier_targets大部分是0
  2. fg_mask过滤掉了大部分目标
  3. Fourier loss计算有问题
"""

import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.data import build_dataloader

print("="*80)
print("🔍 Fourier Loss 诊断脚本")
print("="*80)
print()

# 加载模型和数据
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')
model.model.eval()

# 构建dataloader
data_dict = model.model.yaml
data_dict['path'] = '/root/autodl-tmp/calibration_dataset'
data_dict['train'] = 'train/images'
data_dict['val'] = 'valid/images'

from ultralytics.data import YOLODataset
from ultralytics.data.augment import Compose, Format

# 创建数据集（最小化数据增强）
dataset = YOLODataset(
    img_path='/root/autodl-tmp/calibration_dataset/train/images',
    imgsz=640,
    cache=False,
    augment=False,
    hyp={},
    prefix='train: ',
    rect=False,
    batch_size=8,
    stride=32,
    pad=0.0,
    single_cls=False,
    classes=None,
    data=data_dict,
    ft_coef=4,  # 启用Fourier系数
)

# 加载一个batch
dataloader = build_dataloader(
    dataset=dataset,
    batch=8,
    workers=0,
    shuffle=False,
    rank=-1,
)

print("✅ 数据集加载完成")
print()

# 获取一个batch
batch = next(iter(dataloader))
print(f"📦 Batch信息:")
print(f"   - img shape: {batch['img'].shape}")
print(f"   - batch_idx: {batch['batch_idx'].shape}")
print(f"   - cls: {batch['cls'].shape}")
print(f"   - bboxes: {batch['bboxes'].shape}")

if 'fourier_targets' in batch:
    ft = batch['fourier_targets']
    print(f"\n📊 Fourier Targets 详细分析:")
    print(f"   - shape: {ft.shape}")
    print(f"   - dtype: {ft.dtype}")
    print(f"   - device: {ft.device}")
    print(f"\n   📈 统计信息:")
    print(f"   - min: {ft.min().item():.6f}")
    print(f"   - max: {ft.max().item():.6f}")
    print(f"   - mean: {ft.mean().item():.6f}")
    print(f"   - std: {ft.std().item():.6f}")
    
    # 检查非零情况
    non_zero_per_sample = (ft.abs().sum(dim=1) > 1e-6).sum().item()
    total_samples = ft.shape[0]
    print(f"\n   ✅ 非零样本: {non_zero_per_sample} / {total_samples} ({non_zero_per_sample/total_samples*100:.1f}%)")
    
    # 检查每个维度的非零情况
    print(f"\n   📋 每个维度的非零率:")
    for i in range(min(10, ft.shape[1])):  # 只显示前10个维度
        non_zero_count = (ft[:, i].abs() > 1e-6).sum().item()
        print(f"      维度{i}: {non_zero_count}/{total_samples} ({non_zero_count/total_samples*100:.1f}%)")
    
    # 检查中心点 (a0, c0)
    print(f"\n   🎯 中心点 (a0, c0):")
    print(f"      a0 范围: [{ft[:, 0].min().item():.4f}, {ft[:, 0].max().item():.4f}]")
    print(f"      c0 范围: [{ft[:, 1].min().item():.4f}, {ft[:, 1].max().item():.4f}]")
    
    # 检查系数部分
    if ft.shape[1] > 2:
        coefs = ft[:, 2:]
        print(f"\n   📐 Fourier系数 (a1, b1, c1, d1, ...):")
        print(f"      范围: [{coefs.min().item():.6f}, {coefs.max().item():.6f}]")
        print(f"      均值: {coefs.mean().item():.6f}")
        print(f"      非零率: {(coefs.abs() > 1e-6).float().mean().item()*100:.1f}%")
        
        # 检查是否有异常大或异常小的值
        too_large = (coefs.abs() > 1.0).sum().item()
        too_small = (coefs.abs() < 1e-9).sum().item() - (coefs == 0).sum().item()
        print(f"\n   ⚠️ 异常值检查:")
        print(f"      > 1.0 (未归一化？): {too_large} / {coefs.numel()}")
        print(f"      < 1e-9 (太小？): {too_small} / {coefs.numel()}")
else:
    print(f"\n❌ 错误: batch中没有'fourier_targets'!")
    print(f"   可用的keys: {list(batch.keys())}")

print()
print("="*80)
print("🔍 诊断完成")
print("="*80)
print()

print("💡 建议:")
print()

if 'fourier_targets' in batch:
    ft = batch['fourier_targets']
    non_zero_ratio = (ft.abs().sum(dim=1) > 1e-6).float().mean().item()
    
    if non_zero_ratio < 0.1:
        print("❌ 问题1: 超过90%的fourier_targets是0!")
        print("   原因: ft_coeffs在数据增强过程中被破坏或过滤掉了")
        print("   解决方案:")
        print("      1. 检查RandomPerspective的归一化日志")
        print("      2. 检查Mosaic的ft_coeffs拼接逻辑")
        print("      3. 确认.ft文件是否存在且有效")
    elif ft[:, 2:].abs().max().item() > 1.0:
        print("❌ 问题2: fourier_targets未归一化（值>1.0）!")
        print("   原因: 归一化逻辑未执行或执行错误")
        print("   解决方案:")
        print("      1. 确认RandomPerspective.__call__执行了归一化")
        print("      2. 检查self.size是否正确")
    elif ft[:, 2:].abs().mean().item() < 1e-4:
        print("⚠️ 问题3: fourier_targets值太小（<0.0001）!")
        print("   原因: 归一化后系数变得极小")
        print("   这是正常的！解决方案:")
        print("      1. 提高Fourier loss权重（10x-100x）")
        print("      2. 当前权重应该足够（ft_xy_weight=10.0, ft_coef_weight=0.5）")
    else:
        print("✅ fourier_targets看起来正常!")
        print("   如果Fourier loss占比仍然很低，可能原因:")
        print("      1. fg_mask过滤掉了太多目标")
        print("      2. TAL匹配没有匹配到足够的正样本")
        print("      3. Fourier loss计算有bug")
else:
    print("❌ 致命错误: 没有fourier_targets!")
    print("   检查:")
    print("      1. 模型是否有FTInfer头")
    print("      2. 数据集是否加载了ft_coeffs")
    print("      3. 训练配置中ft_coef是否>0")

print()

