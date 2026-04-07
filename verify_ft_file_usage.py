#!/usr/bin/env python3
"""
🔍 验证.ft文件是否真正被使用

检查点：
1. .ft文件内容是什么？
2. 加载后的ft_coeffs是什么？
3. 训练时batch中的fourier_targets是什么？
4. 是否与.ft文件内容一致？
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset

print("="*80)
print("🔍 验证.ft文件是否真正被使用")
print("="*80)
print()

# ========== 1. 检查.ft文件原始内容 ==========
print("📋 [步骤1] 检查.ft文件原始内容...")
print()

ft_dir = Path("/root/autodl-tmp/calibration_dataset/train")
ft_files = list(ft_dir.glob("*.ft"))[:3]  # 检查前3个文件

ft_file_data = {}
for ft_file in ft_files:
    with open(ft_file, 'r') as f:
        lines = f.read().strip().splitlines()
        print(f"📄 文件: {ft_file.name}")
        print(f"   行数: {len(lines)}")
        if len(lines) > 0:
            # 第一行：class_id + 傅里叶系数
            parts = lines[0].split()
            class_id = int(parts[0])
            ft_coeffs = [float(x) for x in parts[1:]]
            print(f"   第一行: class={class_id}, ft_length={len(ft_coeffs)}")
            print(f"   系数前5个: {ft_coeffs[:5]}")
            print(f"   系数范围: [{min(ft_coeffs):.4f}, {max(ft_coeffs):.4f}]")
            
            # 存储用于后续对比
            ft_file_data[ft_file.stem] = {
                'coeffs': ft_coeffs,
                'class_id': class_id
            }
        print()

# ========== 2. 检查数据集加载后的ft_coeffs ==========
print("📋 [步骤2] 检查数据集加载后的ft_coeffs...")
print()

# 创建数据集（不使用dataloader，直接访问）
from ultralytics.data.dataset import YOLODataset

# 🔧 ft_coef需要通过data字典传递
data_dict = {
    'ft_coef': 4,  # 关键：启用傅里叶系数加载
    'path': '/root/autodl-tmp/calibration_dataset',
    'train': 'train',
    'val': 'valid',
    'names': {0: 'class0', 1: 'class1', 2: 'class2', 3: 'class3', 4: 'class4', 5: 'class5', 6: 'class6', 7: 'class7'},
}

# 创建默认hyp参数
from ultralytics.cfg import get_cfg
from types import SimpleNamespace

default_cfg = get_cfg()
hyp = SimpleNamespace(**{
    'hsv_h': 0.0,
    'hsv_s': 0.0,
    'hsv_v': 0.0,
    'degrees': 0.0,
    'translate': 0.0,
    'scale': 0.0,
    'shear': 0.0,
    'perspective': 0.0,
    'flipud': 0.0,
    'fliplr': 0.0,
    'mosaic': 0.0,
    'mixup': 0.0,
    'copy_paste': 0.0,
    'mask_ratio': 4,
    'overlap_mask': True,
})

dataset = YOLODataset(
    img_path='/root/autodl-tmp/calibration_dataset/train',
    imgsz=640,
    batch_size=8,
    augment=False,
    hyp=hyp,  # 提供hyp对象
    rect=False,
    cache=False,
    single_cls=False,
    stride=32,
    pad=0.0,
    prefix='train: ',
    data=data_dict,  # 通过data字典传递ft_coef
)

# 检查前3个样本
for i in range(min(3, len(dataset))):
    label = dataset.labels[i]
    img_file = Path(dataset.im_files[i])
    
    print(f"📄 样本{i}: {img_file.name}")
    
    if 'ft_coeffs' in label:
        ft_coeffs = label['ft_coeffs']  # numpy array [n_objs, 18]
        print(f"   ft_coeffs shape: {ft_coeffs.shape}")
        print(f"   对象数: {ft_coeffs.shape[0]}")
        
        if ft_coeffs.shape[0] > 0:
            # 第一个对象的系数
            first_obj = ft_coeffs[0]
            print(f"   第一个对象:")
            print(f"     中心点: [{first_obj[0]:.4f}, {first_obj[1]:.4f}]")
            print(f"     系数前5个: {first_obj[2:7].tolist()}")
            print(f"     系数范围: [{first_obj[2:].min():.4f}, {first_obj[2:].max():.4f}]")
            
            # 对比原始.ft文件
            ft_stem = img_file.stem
            if ft_stem in ft_file_data:
                original = ft_file_data[ft_stem]['coeffs']
                loaded = first_obj.tolist()
                
                # 比较（跳过中心点，只比较系数部分）
                if len(loaded) >= 7 and len(original) >= 5:
                    print(f"\n   🔍 对比原始.ft文件:")
                    print(f"     原始前5个: {original[:5]}")
                    print(f"     加载后的: {loaded[2:7]}")
                    
                    # 检查是否匹配
                    if np.allclose(loaded[2:7], original[:5], atol=1e-4):
                        print(f"     ✅ 匹配！使用的是.ft文件数据")
                    else:
                        print(f"     ❌ 不匹配！可能是从bbox生成的")
    else:
        print(f"   ⚠️ 没有ft_coeffs字段")
    
    print()

# ========== 3. 检查batch数据中的fourier_targets ==========
print("📋 [步骤3] 检查batch数据中的fourier_targets...")
print()

# 创建dataloader
from torch.utils.data import DataLoader

# 使用标准PyTorch DataLoader
dataloader = DataLoader(
    dataset=dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    collate_fn=dataset.collate_fn,  # 使用YOLODataset的collate_fn
    pin_memory=False,
)

# 获取一个batch
batch = next(iter(dataloader))

print(f"📦 Batch keys: {batch.keys()}")
print()

if 'fourier_targets' in batch:
    ft_targets = batch['fourier_targets']
    ft_batch_idx = batch.get('ft_batch_idx', None)
    
    print(f"✅ fourier_targets 存在:")
    print(f"   shape: {ft_targets.shape}")
    print(f"   dtype: {ft_targets.dtype}")
    print(f"   device: {ft_targets.device}")
    print()
    
    if ft_targets.shape[0] > 0:
        print(f"   第一个对象的fourier_target:")
        first = ft_targets[0]
        print(f"     中心点: [{first[0]:.4f}, {first[1]:.4f}]")
        print(f"     系数前5个: {first[2:7].tolist()}")
        print(f"     系数范围: [{first[2:].min():.4f}, {first[2:].max():.4f}]")
        print()
        
        # 检查数值范围是否合理（真实轮廓vs矩形）
        coef_mean = first[2:].abs().mean().item()
        coef_max = first[2:].abs().max().item()
        
        print(f"   📊 数值特征:")
        print(f"     系数绝对值均值: {coef_mean:.4f}")
        print(f"     系数绝对值最大: {coef_max:.4f}")
        print()
        
        if coef_max < 0.01:
            print(f"   ⚠️ 警告：系数非常小，可能是矩形bbox生成的")
        elif coef_mean > 0.05:
            print(f"   ✅ 可能：系数有变化，可能是真实轮廓数据")
        
    if ft_batch_idx is not None:
        print(f"   ft_batch_idx: {ft_batch_idx}")
    
else:
    print(f"❌ batch中没有fourier_targets！")
    print(f"   这意味着数据没有被正确加载")

print()
print("="*80)
print("✅ 验证完成")
print("="*80)
print()

# ========== 4. 总结 ==========
print("📊 验证总结:")
print()
print("如果看到:")
print("  ✅ '匹配！使用的是.ft文件数据' → .ft文件被正确使用")
print("  ✅ 'fourier_targets 存在' → 数据传递到训练流程")
print("  ✅ 系数有显著变化 → 真实轮廓数据，不是矩形")
print()
print("如果看到:")
print("  ❌ '不匹配！可能是从bbox生成的' → 没有使用.ft文件")
print("  ❌ '没有fourier_targets' → 数据加载失败")
print("  ⚠️ 系数非常小 → 可能是矩形bbox数据")
print()
print("="*80)

