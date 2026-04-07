#!/usr/bin/env python3
"""
快速检查数据集是否可以正常加载
"""
import os
import yaml
import torch
from pathlib import Path

print("="*80)
print("🔍 数据集快速检查")
print("="*80)

# 1. 检查配置文件
data_yaml = '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'
print(f"\n1️⃣  检查配置文件: {data_yaml}")

if not os.path.exists(data_yaml):
    print("   ❌ 文件不存在！")
    exit(1)

with open(data_yaml, 'r') as f:
    data_config = yaml.safe_load(f)

print("   ✅ 文件存在")
print(f"   - Classes: {data_config.get('nc', 'N/A')}")
print(f"   - Names: {data_config.get('names', 'N/A')}")

# 2. 检查训练集路径
train_path = data_config.get('train', None)
if train_path:
    if not os.path.isabs(train_path):
        train_path = os.path.join(os.path.dirname(data_yaml), train_path)
    
    print(f"\n2️⃣  检查训练集: {train_path}")
    
    if os.path.exists(train_path):
        print("   ✅ 路径存在")
        
        # 检查是否是文件还是目录
        if os.path.isfile(train_path):
            print(f"   - 类型: 文件（列表）")
            with open(train_path, 'r') as f:
                lines = f.readlines()
            print(f"   - 图片数量: {len(lines)}")
            
            # 检查第一张图片
            if lines:
                first_img = lines[0].strip()
                print(f"   - 第一张图片: {first_img}")
                if os.path.exists(first_img):
                    print("     ✅ 图片文件存在")
                else:
                    print("     ❌ 图片文件不存在！")
        
        elif os.path.isdir(train_path):
            print(f"   - 类型: 目录")
            imgs = list(Path(train_path).rglob('*.jpg')) + list(Path(train_path).rglob('*.png'))
            print(f"   - 图片数量: {len(imgs)}")
    else:
        print("   ❌ 路径不存在！")
        exit(1)
else:
    print("\n2️⃣  ❌ 配置文件中没有 'train' 字段！")
    exit(1)

# 3. 检查验证集
val_path = data_config.get('val', None)
if val_path:
    if not os.path.isabs(val_path):
        val_path = os.path.join(os.path.dirname(data_yaml), val_path)
    
    print(f"\n3️⃣  检查验证集: {val_path}")
    
    if os.path.exists(val_path):
        print("   ✅ 路径存在")
        
        if os.path.isfile(val_path):
            with open(val_path, 'r') as f:
                lines = f.readlines()
            print(f"   - 图片数量: {len(lines)}")
        elif os.path.isdir(val_path):
            imgs = list(Path(val_path).rglob('*.jpg')) + list(Path(val_path).rglob('*.png'))
            print(f"   - 图片数量: {len(imgs)}")
    else:
        print("   ❌ 路径不存在！")

# 4. 尝试加载一个样本
print(f"\n4️⃣  尝试加载数据样本...")

try:
    import sys
    official_path = '/root/autodl-tmp/ultralytics-main/ultralytics-official'
    if official_path not in sys.path:
        sys.path.insert(0, official_path)
    
    from ultralytics.data import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    
    # 检查数据集
    print("   - 正在验证数据集...")
    dataset_info = check_det_dataset(data_yaml)
    print(f"   ✅ 数据集验证通过")
    print(f"   - 训练集: {dataset_info.get('train', 'N/A')}")
    print(f"   - 验证集: {dataset_info.get('val', 'N/A')}")
    
except Exception as e:
    print(f"   ⚠️  无法加载数据: {e}")

print("\n" + "="*80)
print("✅ 数据集检查完成")
print("="*80)





