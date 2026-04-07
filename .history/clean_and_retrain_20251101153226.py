#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理所有缓存，删除旧的远程无效标签，重新开始训练
"""

import shutil
from pathlib import Path

print("="*80)
print("🧹 清理并准备重新训练")
print("="*80)

# 1. 删除所有缓存文件
print("\n1. 删除所有缓存")
cache_files = [
    Path("datasets/labels.cache"),
    Path("F:/PPE1/calibration_dataset/train/labels.cache"),
    Path("F:/PPE1/calibration_dataset/valid/labels.cache"),
    Path("F:/PPE1/calibration_dataset/test/labels.cache"),
]

for cache_file in cache_files:
    if cache_file.exists():
        cache_file.unlink()
        print(f"   ✅ 已删除: {cache_file}")

# 2. 删除远程的无效标签文件（class_id >= 8的）
print("\n2. 删除远程的无效标签文件")

# 读取无效文件列表
invalid_files = [
    'Image31_jpg.rf.d316ed58effaeee171f24796b6323e41.txt',
    'Image38_jpg.rf.4e2f1b56a1eca0d680775f1dc3dc2e99.txt',
]

remote_train_labels = Path("F:/PPE1/calibration_dataset/train/labels")

# 实际上应该扫描所有文件
from collections import Counter
deleted_count = 0

txt_files = list(remote_train_labels.glob("*.txt"))
for txt_file in txt_files:
    has_invalid = False
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    if cls_id >= 8:
                        has_invalid = True
                        break
                except ValueError:
                    pass
    
    if has_invalid:
        # 删除.txt和对应的.ft文件
        txt_file.unlink()
        ft_file = txt_file.with_suffix('.ft')
        if ft_file.exists():
            ft_file.unlink()
        deleted_count += 1

print(f"   ✅ 已删除 {deleted_count} 个无效标签文件")

# 3. 验证配置
print("\n3. 验证配置")
import yaml

config_file = Path("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
with open(config_file, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

print(f"   模型nc: {config.get('nc')}")

data_file = Path("datasets/safe.yaml")
with open(data_file, 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   数据集nc: {data_config.get('nc')}")

if config.get('nc') == data_config.get('nc'):
    print(f"   ✅ nc配置一致: {config.get('nc')}")
else:
    print(f"   ⚠️  nc配置不一致！模型={config.get('nc')}, 数据集={data_config.get('nc')}")

# 4. 重新验证模型
print("\n4. 重新验证模型加载")
try:
    from ultralytics import YOLO
    import torch
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 检查检测头
    detect_heads = []
    for i, m in enumerate(model.model.model):
        module_name = m.__class__.__name__
        if 'Detect' in module_name or 'FTInfer' in module_name:
            detect_heads.append((i, module_name, m))
    
    print(f"   检测头数量: {len(detect_heads)}")
    for i, name, m in detect_heads:
        print(f"      层{i} ({name}): nc={m.nc}")
    
    # 测试前向传播输出维度
    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = model.model(x)
    
    if isinstance(out, (list, tuple)):
        for j, o in enumerate(out):
            if isinstance(o, torch.Tensor):
                # 计算通道数
                # 输出格式: [batch, (4+1+nc)*nl, H, W] 对于Detect
                # 或 [batch, ft_length, H, W] 对于FTInfer
                channels = o.shape[1]
                print(f"      输出{j}: shape={o.shape}, 通道数={channels}")
                
                # 如果是标准检测头: channels = (4 bbox + 1 obj + nc classes) * 1
                # 对于YOLOv8的DFL: channels = 4*reg_max + nc = 4*16 + nc = 64 + nc
                if channels >= 64:
                    inferred_nc = channels - 64
                    print(f"         推断nc: {inferred_nc} (64 bbox + nc)")
    
    print(f"   ✅ 模型验证通过")
    
except Exception as e:
    print(f"   ❌ 模型验证失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("✅ 清理完成！现在可以重新训练")
print("="*80)

print(f"""
训练命令:
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  device=0 \\
  patience=20
""")


# -*- coding: utf-8 -*-
"""
清理所有缓存，删除旧的远程无效标签，重新开始训练
"""

import shutil
from pathlib import Path

print("="*80)
print("🧹 清理并准备重新训练")
print("="*80)

# 1. 删除所有缓存文件
print("\n1. 删除所有缓存")
cache_files = [
    Path("datasets/labels.cache"),
    Path("F:/PPE1/calibration_dataset/train/labels.cache"),
    Path("F:/PPE1/calibration_dataset/valid/labels.cache"),
    Path("F:/PPE1/calibration_dataset/test/labels.cache"),
]

for cache_file in cache_files:
    if cache_file.exists():
        cache_file.unlink()
        print(f"   ✅ 已删除: {cache_file}")

# 2. 删除远程的无效标签文件（class_id >= 8的）
print("\n2. 删除远程的无效标签文件")

# 读取无效文件列表
invalid_files = [
    'Image31_jpg.rf.d316ed58effaeee171f24796b6323e41.txt',
    'Image38_jpg.rf.4e2f1b56a1eca0d680775f1dc3dc2e99.txt',
]

remote_train_labels = Path("F:/PPE1/calibration_dataset/train/labels")

# 实际上应该扫描所有文件
from collections import Counter
deleted_count = 0

txt_files = list(remote_train_labels.glob("*.txt"))
for txt_file in txt_files:
    has_invalid = False
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    if cls_id >= 8:
                        has_invalid = True
                        break
                except ValueError:
                    pass
    
    if has_invalid:
        # 删除.txt和对应的.ft文件
        txt_file.unlink()
        ft_file = txt_file.with_suffix('.ft')
        if ft_file.exists():
            ft_file.unlink()
        deleted_count += 1

print(f"   ✅ 已删除 {deleted_count} 个无效标签文件")

# 3. 验证配置
print("\n3. 验证配置")
import yaml

config_file = Path("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
with open(config_file, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

print(f"   模型nc: {config.get('nc')}")

data_file = Path("datasets/safe.yaml")
with open(data_file, 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"   数据集nc: {data_config.get('nc')}")

if config.get('nc') == data_config.get('nc'):
    print(f"   ✅ nc配置一致: {config.get('nc')}")
else:
    print(f"   ⚠️  nc配置不一致！模型={config.get('nc')}, 数据集={data_config.get('nc')}")

# 4. 重新验证模型
print("\n4. 重新验证模型加载")
try:
    from ultralytics import YOLO
    import torch
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 检查检测头
    detect_heads = []
    for i, m in enumerate(model.model.model):
        module_name = m.__class__.__name__
        if 'Detect' in module_name or 'FTInfer' in module_name:
            detect_heads.append((i, module_name, m))
    
    print(f"   检测头数量: {len(detect_heads)}")
    for i, name, m in detect_heads:
        print(f"      层{i} ({name}): nc={m.nc}")
    
    # 测试前向传播输出维度
    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = model.model(x)
    
    if isinstance(out, (list, tuple)):
        for j, o in enumerate(out):
            if isinstance(o, torch.Tensor):
                # 计算通道数
                # 输出格式: [batch, (4+1+nc)*nl, H, W] 对于Detect
                # 或 [batch, ft_length, H, W] 对于FTInfer
                channels = o.shape[1]
                print(f"      输出{j}: shape={o.shape}, 通道数={channels}")
                
                # 如果是标准检测头: channels = (4 bbox + 1 obj + nc classes) * 1
                # 对于YOLOv8的DFL: channels = 4*reg_max + nc = 4*16 + nc = 64 + nc
                if channels >= 64:
                    inferred_nc = channels - 64
                    print(f"         推断nc: {inferred_nc} (64 bbox + nc)")
    
    print(f"   ✅ 模型验证通过")
    
except Exception as e:
    print(f"   ❌ 模型验证失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("✅ 清理完成！现在可以重新训练")
print("="*80)

print(f"""
训练命令:
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  device=0 \\
  patience=20
""")

