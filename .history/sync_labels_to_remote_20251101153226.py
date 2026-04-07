#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将本地清理后的标签同步到F:/PPE1/calibration_dataset/
"""

import shutil
from pathlib import Path
from tqdm import tqdm

print("="*80)
print("🔄 同步清理后的标签到F:/PPE1/calibration_dataset/")
print("="*80)

# 1. 读取数据集分割信息
train_list_file = Path("datasets/train_json.txt")
val_list_file = Path("datasets/val_json.txt")

print(f"\n1. 读取数据集分割")
with open(train_list_file, 'r') as f:
    train_images = [line.strip() for line in f if line.strip()]
print(f"   训练集: {len(train_images)} 张图像")

with open(val_list_file, 'r') as f:
    val_images = [line.strip() for line in f if line.strip()]
print(f"   验证集: {len(val_images)} 张图像")

# 2. 提取文件名（不含路径和扩展名）
train_stems = {Path(img).stem for img in train_images}
val_stems = {Path(img).stem for img in val_images}

print(f"\n2. 准备同步")
print(f"   训练集文件名: {len(train_stems)} 个")
print(f"   验证集文件名: {len(val_stems)} 个")

# 3. 扫描本地标签目录
local_labels_dir = Path("datasets/labels")
local_txt_files = list(local_labels_dir.glob("*.txt"))
local_ft_files = list(local_labels_dir.glob("*.ft"))

print(f"\n3. 本地标签统计")
print(f"   .txt文件: {len(local_txt_files)} 个")
print(f"   .ft文件: {len(local_ft_files)} 个")

# 4. 同步到远程目录
remote_train_labels = Path("F:/PPE1/calibration_dataset/train/labels")
remote_val_labels = Path("F:/PPE1/calibration_dataset/valid/labels")

# 确保远程目录存在
remote_train_labels.mkdir(parents=True, exist_ok=True)
remote_val_labels.mkdir(parents=True, exist_ok=True)

print(f"\n4. 开始同步标签")

# 统计
train_txt_count = 0
train_ft_count = 0
val_txt_count = 0
val_ft_count = 0
skipped_count = 0

# 处理所有.txt文件
print(f"\n   同步 .txt 文件...")
for txt_file in tqdm(local_txt_files, desc="   [TXT]"):
    stem = txt_file.stem
    
    if stem in train_stems:
        dest = remote_train_labels / txt_file.name
        shutil.copy2(txt_file, dest)
        train_txt_count += 1
    elif stem in val_stems:
        dest = remote_val_labels / txt_file.name
        shutil.copy2(txt_file, dest)
        val_txt_count += 1
    else:
        skipped_count += 1

# 处理所有.ft文件
print(f"   同步 .ft 文件...")
for ft_file in tqdm(local_ft_files, desc="   [FT]"):
    stem = ft_file.stem
    
    if stem in train_stems:
        dest = remote_train_labels / ft_file.name
        shutil.copy2(ft_file, dest)
        train_ft_count += 1
    elif stem in val_stems:
        dest = remote_val_labels / ft_file.name
        shutil.copy2(ft_file, dest)
        val_ft_count += 1

print(f"\n5. 同步完成！")
print(f"   训练集: {train_txt_count} 个.txt, {train_ft_count} 个.ft")
print(f"   验证集: {val_txt_count} 个.txt, {val_ft_count} 个.ft")
print(f"   跳过: {skipped_count} 个文件（未在数据集列表中）")

# 6. 删除远程缓存
print(f"\n6. 删除远程缓存")
cache_files = [
    Path("F:/PPE1/calibration_dataset/train/labels.cache"),
    Path("F:/PPE1/calibration_dataset/valid/labels.cache"),
]

for cache_file in cache_files:
    if cache_file.exists():
        cache_file.unlink()
        print(f"   ✅ 已删除: {cache_file}")
    else:
        print(f"   ⏭️  不存在: {cache_file}")

# 7. 验证远程标签（随机抽查）
print(f"\n7. 验证远程标签")
import random
from collections import Counter

def check_remote_labels(label_dir, sample_count=100):
    txt_files = list(label_dir.glob("*.txt"))
    samples = random.sample(txt_files, min(sample_count, len(txt_files)))
    
    class_counts = Counter()
    max_class_id = 0
    
    for txt_file in samples:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        if cls_id > max_class_id:
                            max_class_id = cls_id
                    except ValueError:
                        pass
    
    return class_counts, max_class_id

print(f"\n   检查训练集标签（抽样100个）...")
train_classes, train_max_id = check_remote_labels(remote_train_labels, 100)
print(f"   类别ID: {sorted(train_classes.keys())}")
print(f"   最大class_id: {train_max_id}")

print(f"\n   检查验证集标签（抽样100个）...")
val_classes, val_max_id = check_remote_labels(remote_val_labels, 100)
print(f"   类别ID: {sorted(val_classes.keys())}")
print(f"   最大class_id: {val_max_id}")

if train_max_id < 8 and val_max_id < 8:
    print(f"\n✅ 验证通过！所有类别ID < 8")
else:
    print(f"\n❌ 警告：仍有无效的class_id!")

print("\n" + "="*80)
print("✅ 同步完成！现在可以重新训练")
print("="*80)
print(f"""
训练命令:
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  device=0
""")


# -*- coding: utf-8 -*-
"""
将本地清理后的标签同步到F:/PPE1/calibration_dataset/
"""

import shutil
from pathlib import Path
from tqdm import tqdm

print("="*80)
print("🔄 同步清理后的标签到F:/PPE1/calibration_dataset/")
print("="*80)

# 1. 读取数据集分割信息
train_list_file = Path("datasets/train_json.txt")
val_list_file = Path("datasets/val_json.txt")

print(f"\n1. 读取数据集分割")
with open(train_list_file, 'r') as f:
    train_images = [line.strip() for line in f if line.strip()]
print(f"   训练集: {len(train_images)} 张图像")

with open(val_list_file, 'r') as f:
    val_images = [line.strip() for line in f if line.strip()]
print(f"   验证集: {len(val_images)} 张图像")

# 2. 提取文件名（不含路径和扩展名）
train_stems = {Path(img).stem for img in train_images}
val_stems = {Path(img).stem for img in val_images}

print(f"\n2. 准备同步")
print(f"   训练集文件名: {len(train_stems)} 个")
print(f"   验证集文件名: {len(val_stems)} 个")

# 3. 扫描本地标签目录
local_labels_dir = Path("datasets/labels")
local_txt_files = list(local_labels_dir.glob("*.txt"))
local_ft_files = list(local_labels_dir.glob("*.ft"))

print(f"\n3. 本地标签统计")
print(f"   .txt文件: {len(local_txt_files)} 个")
print(f"   .ft文件: {len(local_ft_files)} 个")

# 4. 同步到远程目录
remote_train_labels = Path("F:/PPE1/calibration_dataset/train/labels")
remote_val_labels = Path("F:/PPE1/calibration_dataset/valid/labels")

# 确保远程目录存在
remote_train_labels.mkdir(parents=True, exist_ok=True)
remote_val_labels.mkdir(parents=True, exist_ok=True)

print(f"\n4. 开始同步标签")

# 统计
train_txt_count = 0
train_ft_count = 0
val_txt_count = 0
val_ft_count = 0
skipped_count = 0

# 处理所有.txt文件
print(f"\n   同步 .txt 文件...")
for txt_file in tqdm(local_txt_files, desc="   [TXT]"):
    stem = txt_file.stem
    
    if stem in train_stems:
        dest = remote_train_labels / txt_file.name
        shutil.copy2(txt_file, dest)
        train_txt_count += 1
    elif stem in val_stems:
        dest = remote_val_labels / txt_file.name
        shutil.copy2(txt_file, dest)
        val_txt_count += 1
    else:
        skipped_count += 1

# 处理所有.ft文件
print(f"   同步 .ft 文件...")
for ft_file in tqdm(local_ft_files, desc="   [FT]"):
    stem = ft_file.stem
    
    if stem in train_stems:
        dest = remote_train_labels / ft_file.name
        shutil.copy2(ft_file, dest)
        train_ft_count += 1
    elif stem in val_stems:
        dest = remote_val_labels / ft_file.name
        shutil.copy2(ft_file, dest)
        val_ft_count += 1

print(f"\n5. 同步完成！")
print(f"   训练集: {train_txt_count} 个.txt, {train_ft_count} 个.ft")
print(f"   验证集: {val_txt_count} 个.txt, {val_ft_count} 个.ft")
print(f"   跳过: {skipped_count} 个文件（未在数据集列表中）")

# 6. 删除远程缓存
print(f"\n6. 删除远程缓存")
cache_files = [
    Path("F:/PPE1/calibration_dataset/train/labels.cache"),
    Path("F:/PPE1/calibration_dataset/valid/labels.cache"),
]

for cache_file in cache_files:
    if cache_file.exists():
        cache_file.unlink()
        print(f"   ✅ 已删除: {cache_file}")
    else:
        print(f"   ⏭️  不存在: {cache_file}")

# 7. 验证远程标签（随机抽查）
print(f"\n7. 验证远程标签")
import random
from collections import Counter

def check_remote_labels(label_dir, sample_count=100):
    txt_files = list(label_dir.glob("*.txt"))
    samples = random.sample(txt_files, min(sample_count, len(txt_files)))
    
    class_counts = Counter()
    max_class_id = 0
    
    for txt_file in samples:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        if cls_id > max_class_id:
                            max_class_id = cls_id
                    except ValueError:
                        pass
    
    return class_counts, max_class_id

print(f"\n   检查训练集标签（抽样100个）...")
train_classes, train_max_id = check_remote_labels(remote_train_labels, 100)
print(f"   类别ID: {sorted(train_classes.keys())}")
print(f"   最大class_id: {train_max_id}")

print(f"\n   检查验证集标签（抽样100个）...")
val_classes, val_max_id = check_remote_labels(remote_val_labels, 100)
print(f"   类别ID: {sorted(val_classes.keys())}")
print(f"   最大class_id: {val_max_id}")

if train_max_id < 8 and val_max_id < 8:
    print(f"\n✅ 验证通过！所有类别ID < 8")
else:
    print(f"\n❌ 警告：仍有无效的class_id!")

print("\n" + "="*80)
print("✅ 同步完成！现在可以重新训练")
print("="*80)
print(f"""
训练命令:
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  device=0
""")

