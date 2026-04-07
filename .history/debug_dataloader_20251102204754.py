#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)


"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)




"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)


"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)




"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)


"""
调试数据加载器，检查batch中的标签数据
"""

import torch
from ultralytics.data import build_dataloader
from ultralytics.utils import LOGGER
import yaml

print("="*80)
print("🔍 调试数据加载器")
print("="*80)

# 1. 加载数据集配置
print("\n1. 加载配置")
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   nc: {data_config['nc']}")
print(f"   ft_coef: {data_config.get('ft_coef', 'N/A')}")
print(f"   train: {data_config['train']}")

# 2. 创建数据加载器
print("\n2. 创建数据加载器")
try:
    # 使用Ultralytics的build_dataloader
    from ultralytics.data.build import build_dataloader as build_yolo_dataloader
    
    dataloader, dataset = build_yolo_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config  # 传递整个data配置，包括ft_coef
    )
    
    print(f"   ✅ 数据加载器创建成功")
    print(f"   数据集大小: {len(dataset)}")
    print(f"   Batch数量: {len(dataloader)}")
    
except Exception as e:
    print(f"   ❌ 创建失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 3. 获取第一个batch
print("\n3. 检查第一个batch")
for i, batch in enumerate(dataloader):
    print(f"\n   Batch {i}:")
    print(f"   类型: {type(batch)}")
    
    if isinstance(batch, dict):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"      {key}: shape={value.shape}, dtype={value.dtype}")
                if key == 'cls':
                    print(f"         unique classes: {torch.unique(value).tolist()}")
                    print(f"         sample: {value[:10].tolist() if len(value) > 0 else 'empty'}")
                elif key == 'bboxes':
                    print(f"         min={value.min().item():.4f}, max={value.max().item():.4f}")
                    print(f"         sample (first 3):\n{value[:3] if len(value) > 0 else 'empty'}")
                elif key == 'batch_idx':
                    print(f"         unique: {torch.unique(value).tolist()}")
            else:
                print(f"      {key}: {type(value)}")
    
    # 只检查第一个batch
    if i == 0:
        break

print("\n4. 检查数据集的labels")
# 随机检查几个样本
import random
samples = random.sample(range(len(dataset)), min(5, len(dataset)))

for idx in samples:
    try:
        sample = dataset[idx]
        print(f"\n   样本 {idx}:")
        if isinstance(sample, dict):
            if 'cls' in sample:
                print(f"      cls: {sample['cls'].shape if isinstance(sample['cls'], torch.Tensor) else sample['cls']}")
            if 'bboxes' in sample:
                print(f"      bboxes: {sample['bboxes'].shape if isinstance(sample['bboxes'], torch.Tensor) else sample['bboxes']}")
            if 'ft_coeffs' in sample:
                print(f"      ft_coeffs: {sample['ft_coeffs'].shape if isinstance(sample['ft_coeffs'], torch.Tensor) else sample['ft_coeffs']}")
    except Exception as e:
        print(f"      ❌ 加载失败: {e}")

print("\n" + "="*80)
print("调试完成")
print("="*80)



