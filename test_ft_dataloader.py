#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试YOLOv8数据加载器是否正确加载FT标签
"""

import yaml
from ultralytics.data.dataset import YOLODataset
from pathlib import Path

print("="*80)
print("🧪 测试YOLOv8数据加载器 - FT标签加载")
print("="*80)

# 加载配置
config_path = "datasets/safe.yaml"
with open(config_path, 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"\n📊 配置信息:")
print(f"  nc: {data_config.get('nc')}")
print(f"  ft_coef: {data_config.get('ft_coef')}")
print(f"  lamda: {data_config.get('lamda')}")
print(f"  d0: {data_config.get('d0')}")

# 创建数据集
print(f"\n🔄 创建数据集...")
try:
    # 读取训练集图像列表
    with open(data_config['train'], 'r') as f:
        img_files = [line.strip() for line in f if line.strip()]
    
    print(f"  训练集图像数量: {len(img_files)}")
    
    # 创建Dataset实例
    dataset = YOLODataset(
        img_path=str(Path(data_config['train']).parent),
        imgsz=640,
        data=data_config,
        task='detect',
        augment=False,
        prefix='train: '
    )
    
    print(f"✅ 数据集创建成功！")
    print(f"  ft_coef: {dataset.ft_coef}")
    print(f"  ft_length: {dataset.ft_length}")
    
    # 检查第一个样本
    print(f"\n📦 检查第一个样本...")
    labels = dataset.labels
    if len(labels) > 0:
        lb = labels[0]
        print(f"  im_file: {Path(lb['im_file']).name}")
        print(f"  shape: {lb['shape']}")
        print(f"  cls: {lb['cls'].shape}")
        print(f"  bboxes: {lb['bboxes'].shape}")
        
        if 'ft_coeffs' in lb:
            print(f"  ✅ ft_coeffs: {lb['ft_coeffs'].shape}")
            print(f"     期望形状: [n_objs, {2 + 4 * dataset.ft_coef}]")
            if lb['ft_coeffs'].shape[0] > 0:
                print(f"     第一个目标的FT系数: {lb['ft_coeffs'][0][:6]}... (显示前6维)")
        else:
            print(f"  ❌ 没有找到 ft_coeffs!")
    
    # 统计有多少样本有FT系数
    print(f"\n📊 统计FT系数:")
    has_ft = sum(1 for lb in labels if 'ft_coeffs' in lb and lb['ft_coeffs'].shape[0] > 0)
    print(f"  总样本数: {len(labels)}")
    print(f"  有FT系数的样本: {has_ft}")
    
    if has_ft == len(labels):
        print(f"\n✅ 所有样本都成功加载了FT系数!")
    else:
        print(f"\n⚠️  部分样本缺少FT系数")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("="*80)

