#!/usr/bin/env python3
"""
深度诊断ft_coef不匹配问题
找出数据和模型ft_coef不一致的根本原因
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import yaml
import numpy as np
from pathlib import Path

print("="*80)
print("🔍 深度诊断：ft_coef不匹配问题")
print("="*80)
print()

# ========== 步骤1：检查data.yaml配置 ==========
print("步骤1：检查data.yaml配置")
print("-"*80)

data_yaml_path = 'datasets/safe.yaml'
with open(data_yaml_path) as f:
    data_dict = yaml.safe_load(f)

yaml_ft_coef = data_dict.get('ft_coef', 0)
print(f"  data.yaml中的ft_coef: {yaml_ft_coef}")
print()

# ========== 步骤2：检查cache文件 ==========
print("步骤2：检查cache文件")
print("-"*80)

cache_path = Path('datasets/calibration_dataset/train/labels.cache')
if cache_path.exists():
    print(f"  ✅ 找到cache文件: {cache_path}")
    
    # 读取cache
    import pickle
    try:
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        
        print(f"  Cache版本: {cache.get('version', 'unknown')}")
        print(f"  Cache中的labels数量: {len(cache.get('labels', []))}")
        
        # 检查第一个label
        if 'labels' in cache and len(cache['labels']) > 0:
            first_label = cache['labels'][0]
            if 'ft_coeffs' in first_label:
                ft_shape = first_label['ft_coeffs'].shape
                cache_ft_len = ft_shape[1] if len(ft_shape) > 1 else 0
                cache_ft_coef = (cache_ft_len - 2) // 4 if cache_ft_len > 2 else 0
                
                print(f"  Cache中第一个label的ft_coeffs shape: {ft_shape}")
                print(f"  推断的ft_coef: {cache_ft_coef} (ft_len={cache_ft_len})")
                print()
                
                if cache_ft_coef != yaml_ft_coef:
                    print("  🚨 发现不匹配！")
                    print(f"     data.yaml: ft_coef={yaml_ft_coef}")
                    print(f"     cache:     ft_coef={cache_ft_coef}")
                    print()
                    print("  原因：cache文件存储的是旧数据")
                    print("  解决：删除cache文件，重新加载")
                else:
                    print("  ✅ cache与data.yaml一致")
            else:
                print("  ⚠️ cache中没有ft_coeffs字段")
        
    except Exception as e:
        print(f"  ❌ 读取cache失败: {e}")
else:
    print(f"  ⚠️ cache文件不存在: {cache_path}")

print()

# ========== 步骤3：检查.ft文件 ==========
print("步骤3：检查.ft文件")
print("-"*80)

# 查找第一个.ft文件
train_txt = data_dict['train']
if not Path(train_txt).is_absolute():
    train_txt = str(Path('datasets') / train_txt)

print(f"  train路径: {train_txt}")

# 读取第一个图像路径
if Path(train_txt).exists():
    with open(train_txt) as f:
        img_paths = [line.strip() for line in f.readlines() if line.strip()]
    
    if len(img_paths) > 0:
        first_img = img_paths[0]
        print(f"  第一个图像: {first_img}")
        
        # 构造.ft路径
        label_file = Path(first_img).parent.parent / 'labels' / Path(first_img).stem
        ft_file = label_file.with_suffix('.ft')
        
        print(f"  对应.ft文件: {ft_file}")
        
        if ft_file.exists():
            print(f"  ✅ .ft文件存在")
            
            with open(ft_file) as f:
                lines = f.readlines()
            
            if len(lines) > 0:
                first_line = lines[0].strip().split()
                ft_data_len = len(first_line) - 1  # 跳过class_id
                ft_file_coef = (ft_data_len - 2) // 4 if ft_data_len > 2 else 0
                
                print(f"  第一行数据长度: {len(first_line)} (class + {ft_data_len}维系数)")
                print(f"  推断的ft_coef: {ft_file_coef} (ft_len={ft_data_len})")
                print()
                
                if ft_file_coef != yaml_ft_coef:
                    print("  🚨 发现不匹配！")
                    print(f"     data.yaml: ft_coef={yaml_ft_coef}")
                    print(f"     .ft文件:   ft_coef={ft_file_coef}")
                    print()
                    print("  原因：.ft文件是用旧的ft_coef生成的")
                    print("  解决：删除.ft文件，让系统从bbox重新生成")
                else:
                    print("  ✅ .ft文件与data.yaml一致")
        else:
            print(f"  ⚠️ .ft文件不存在，将从bbox自动生成")
else:
    print(f"  ❌ train.txt不存在: {train_txt}")

print()

# ========== 步骤4：汇总结果 ==========
print("="*80)
print("🎯 诊断结果")
print("="*80)
print()

print("配置:")
print(f"  data.yaml ft_coef: {yaml_ft_coef}")
print()

print("实际数据:")
if cache_path.exists():
    print(f"  cache ft_coef: {cache_ft_coef if 'cache_ft_coef' in locals() else '未知'}")
if 'ft_file_coef' in locals():
    print(f"  .ft文件 ft_coef: {ft_file_coef}")
print()

print("="*80)
print("🔧 解决方案")
print("="*80)
print()

if cache_path.exists() and 'cache_ft_coef' in locals() and cache_ft_coef != yaml_ft_coef:
    print("⭐ 方案1：删除cache（推荐）")
    print()
    print(f"  rm -f {cache_path}")
    print(f"  python train_yolov8n_fourier_COMPLETE.py")
    print()
    print("  效果：重新加载数据，使用最新的ft_coef=4")
    print()

if 'ft_file_coef' in locals() and ft_file_coef != yaml_ft_coef:
    print("⭐ 方案2：删除.ft文件")
    print()
    print("  rm -f datasets/calibration_dataset/train/labels/*.ft")
    print("  rm -f datasets/calibration_dataset/val/labels/*.ft")
    print("  python train_yolov8n_fourier_COMPLETE.py")
    print()
    print("  效果：从bbox重新生成，使用ft_coef=4")
    print()

print("⭐ 方案3：使用自动对齐（已实现）")
print()
print("  直接训练，损失函数会自动对齐到term=3")
print("  python train_yolov8n_fourier_COMPLETE.py")
print()
print("  效果：使用term=3，略低于term=4但仍有效")
print()

print("="*80)

