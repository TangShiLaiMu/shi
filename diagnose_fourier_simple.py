#!/usr/bin/env python3
"""
简化版诊断脚本：直接检查.ft文件和数据加载
避免导入整个YOLO模块
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("="*80)
print("🔍 Fourier Loss 简化诊断")
print("="*80)
print()

# 1. 检查.ft文件
print("📁 检查.ft文件...")
dataset_path = Path('/root/autodl-tmp/calibration_dataset')
train_labels = dataset_path / 'train' / 'labels'
train_ft_files = list(train_labels.glob('*.ft'))

print(f"   找到 {len(train_ft_files)} 个.ft文件")

if len(train_ft_files) == 0:
    print("   ❌ 错误: 没有找到.ft文件！")
    print("   傅里叶系数将从bbox生成（只是矩形，不是真实轮廓）")
else:
    print(f"   ✅ 找到.ft文件")
    
    # 检查几个.ft文件的内容
    print(f"\n   📊 检查前3个.ft文件:")
    for i, ft_file in enumerate(train_ft_files[:3]):
        with open(ft_file, 'r') as f:
            lines = f.readlines()
            if len(lines) > 0:
                first_line = lines[0].strip().split()
                print(f"      {ft_file.name}: {len(lines)}行, 第1行: {len(first_line)}列")
                if len(first_line) >= 3:
                    # 显示前几个值
                    values = [float(x) for x in first_line[1:6]]  # 跳过class_id
                    print(f"         前5个值: {values}")

print()

# 2. 直接加载一个batch的数据
print("📦 加载一个样本...")

# 找一个有.ft文件的样本
sample_ft = train_ft_files[0] if len(train_ft_files) > 0 else None
sample_txt = sample_ft.with_suffix('.txt') if sample_ft else None

if sample_txt and sample_txt.exists():
    print(f"   样本: {sample_txt.name}")
    
    # 读取bbox
    with open(sample_txt, 'r') as f:
        labels = np.array([list(map(float, x.split())) for x in f.read().strip().splitlines()])
    
    print(f"   bbox数量: {len(labels)}")
    print(f"   bbox格式: [class, x, y, w, h]")
    print(f"   第1个bbox: {labels[0] if len(labels) > 0 else 'None'}")
    
    # 读取ft_coeffs
    if sample_ft and sample_ft.exists():
        with open(sample_ft, 'r') as f:
            ft_data = np.array([list(map(float, x.split()[1:])) for x in f.read().strip().splitlines()])
        
        print(f"\n   📐 Fourier系数:")
        print(f"   形状: {ft_data.shape}")
        print(f"   范围: [{ft_data.min():.6f}, {ft_data.max():.6f}]")
        print(f"   均值: {ft_data.mean():.6f}±{ft_data.std():.6f}")
        
        # 检查中心点
        print(f"\n   🎯 中心点 (a0, c0):")
        print(f"      a0: [{ft_data[:, 0].min():.4f}, {ft_data[:, 0].max():.4f}]")
        print(f"      c0: [{ft_data[:, 1].min():.4f}, {ft_data[:, 1].max():.4f}]")
        
        # 检查系数
        if ft_data.shape[1] > 2:
            coefs = ft_data[:, 2:]
            print(f"\n   📊 Fourier系数 (a1, b1, c1, d1, ...):")
            print(f"      范围: [{coefs.min():.6f}, {coefs.max():.6f}]")
            print(f"      均值: {coefs.mean():.6f}±{coefs.std():.6f}")
            print(f"      非零率: {(np.abs(coefs) > 1e-6).mean()*100:.1f}%")
            
            # 关键检查：归一化状态
            if coefs.max() > 1.0 or coefs.min() < -1.0:
                print(f"\n   ⚠️ 警告: 系数值超出[-1, 1]范围！")
                print(f"      可能是像素坐标（未归一化）")
            else:
                print(f"\n   ✅ 系数在[-1, 1]范围内（已归一化）")

print()

# 3. 模拟归一化过程
print("🔧 模拟归一化过程...")
if sample_ft and sample_ft.exists():
    with open(sample_ft, 'r') as f:
        ft_raw = np.array([list(map(float, x.split()[1:])) for x in f.read().strip().splitlines()], dtype=np.float32)
    
    # 假设图像尺寸640x640
    h, w = 640, 640
    
    print(f"   原始ft_coeffs:")
    print(f"      中心: a0∈[{ft_raw[:, 0].min():.3f}, {ft_raw[:, 0].max():.3f}], c0∈[{ft_raw[:, 1].min():.3f}, {ft_raw[:, 1].max():.3f}]")
    if ft_raw.shape[1] > 2:
        print(f"      系数: [{ft_raw[:, 2:].min():.6f}, {ft_raw[:, 2:].max():.6f}]")
    
    # 归一化（如果是像素坐标）
    if ft_raw[:, 0].max() > 1.5:  # 假设是像素坐标
        ft_norm = ft_raw.copy()
        ft_norm[:, 0] /= w
        ft_norm[:, 1] /= h
        
        if ft_raw.shape[1] > 2:
            n_coef = (ft_raw.shape[1] - 2) // 4
            for i in range(n_coef):
                ft_norm[:, 2+4*i+0] /= w  # an
                ft_norm[:, 2+4*i+1] /= w  # bn
                ft_norm[:, 2+4*i+2] /= h  # cn
                ft_norm[:, 2+4*i+3] /= h  # dn
        
        print(f"\n   归一化后:")
        print(f"      中心: a0∈[{ft_norm[:, 0].min():.4f}, {ft_norm[:, 0].max():.4f}], c0∈[{ft_norm[:, 1].min():.4f}, {ft_norm[:, 1].max():.4f}]")
        if ft_norm.shape[1] > 2:
            print(f"      系数: [{ft_norm[:, 2:].min():.6f}, {ft_norm[:, 2:].max():.6f}]")
            print(f"      系数均值: {ft_norm[:, 2:].mean():.6f}")
            print(f"      系数非零率: {(np.abs(ft_norm[:, 2:]) > 1e-6).mean()*100:.1f}%")
    else:
        print(f"\n   ✅ 已经是归一化格式")

print()
print("="*80)
print("📊 诊断总结")
print("="*80)
print()

# 总结
has_ft_files = len(train_ft_files) > 0
ft_normalized = False
ft_values_reasonable = False

if sample_ft and sample_ft.exists():
    with open(sample_ft, 'r') as f:
        ft_check = np.array([list(map(float, x.split()[1:])) for x in f.read().strip().splitlines()])
    
    ft_normalized = ft_check[:, 0].max() <= 1.5
    ft_values_reasonable = (np.abs(ft_check[:, 2:]) > 1e-9).mean() > 0.5

print("✅" if has_ft_files else "❌", f"步骤1: .ft文件存在 ({len(train_ft_files)}个)")
print("✅" if ft_normalized else "⚠️", f"步骤2: ft_coeffs已归一化" if ft_normalized else "步骤2: ft_coeffs是像素坐标（需要归一化）")
print("✅" if ft_values_reasonable else "❌", f"步骤3: ft_coeffs值合理" if ft_values_reasonable else "步骤3: ft_coeffs值太小或全零")

print()
print("💡 建议:")
if not has_ft_files:
    print("   ⚠️ 没有.ft文件，将使用bbox生成矩形轮廓")
    print("   → 这会导致Fourier特征不明显，性能提升有限")
    print("   → 建议使用真实的轮廓数据")
elif not ft_values_reasonable:
    print("   ❌ ft_coeffs值异常（太小或全零）")
    print("   → 检查.ft文件是否正确生成")
    print("   → 检查数据增强是否破坏了ft_coeffs")
else:
    print("   ✅ 数据看起来正常！")
    print("   → 如果Fourier loss仍然很小，可能是：")
    print("      1. fg_mask过滤掉太多目标")
    print("      2. 权重设置太低")
    print("      3. Loss函数对小值不敏感")

print()



