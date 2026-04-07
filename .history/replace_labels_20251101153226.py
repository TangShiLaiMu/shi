#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
彻底替换标签目录
"""

import shutil
from pathlib import Path

print("="*80)
print("🔄 替换标签目录")
print("="*80)

# 1. 备份并删除旧labels
label_dir = Path("datasets/labels")
backup_dir = Path("datasets/labels_old_backup")

if label_dir.exists():
    print(f"\n1. 备份旧标签到: {backup_dir}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(label_dir, backup_dir)
    print(f"   ✅ 备份完成")
    
    print(f"\n2. 删除旧标签目录")
    shutil.rmtree(label_dir)
    label_dir.mkdir(parents=True)
    print(f"   ✅ 已删除并重建")

# 2. 复制新标签
print(f"\n3. 复制新标签（仅8类）")
source_dirs = [
    Path("datasets/labels_train"),
    Path("datasets/labels_valid"),
]

total_copied = 0
for src_dir in source_dirs:
    if not src_dir.exists():
        print(f"   ⚠️  {src_dir} 不存在")
        continue
    
    for ext in ['*.txt', '*.ft']:
        files = list(src_dir.glob(ext))
        for file in files:
            dest = label_dir / file.name
            shutil.copy2(file, dest)
            total_copied += 1
    
    print(f"   ✅ 从 {src_dir.name} 复制完成")

print(f"\n   总计复制: {total_copied} 个文件")

# 3. 验证
print(f"\n4. 验证新标签")
from collections import Counter

txt_files = list(label_dir.glob("*.txt"))
class_counts = Counter()
max_class_id = 0

for txt_file in txt_files[:500]:  # 检查前500个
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

print(f"   检查的文件数: {min(500, len(txt_files))}")
print(f"   类别ID: {sorted(class_counts.keys())}")
print(f"   最大class_id: {max_class_id}")

if max_class_id < 8:
    print(f"\n   ✅ 所有类别ID正确 (< 8)")
else:
    print(f"\n   ❌ 仍有无效class_id!")

# 4. 删除缓存
print(f"\n5. 删除缓存文件")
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
    else:
        print(f"   ⏭️  不存在: {cache_file}")

print(f"\n" + "="*80)
print("✅ 完成！现在可以重新训练")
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
彻底替换标签目录
"""

import shutil
from pathlib import Path

print("="*80)
print("🔄 替换标签目录")
print("="*80)

# 1. 备份并删除旧labels
label_dir = Path("datasets/labels")
backup_dir = Path("datasets/labels_old_backup")

if label_dir.exists():
    print(f"\n1. 备份旧标签到: {backup_dir}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(label_dir, backup_dir)
    print(f"   ✅ 备份完成")
    
    print(f"\n2. 删除旧标签目录")
    shutil.rmtree(label_dir)
    label_dir.mkdir(parents=True)
    print(f"   ✅ 已删除并重建")

# 2. 复制新标签
print(f"\n3. 复制新标签（仅8类）")
source_dirs = [
    Path("datasets/labels_train"),
    Path("datasets/labels_valid"),
]

total_copied = 0
for src_dir in source_dirs:
    if not src_dir.exists():
        print(f"   ⚠️  {src_dir} 不存在")
        continue
    
    for ext in ['*.txt', '*.ft']:
        files = list(src_dir.glob(ext))
        for file in files:
            dest = label_dir / file.name
            shutil.copy2(file, dest)
            total_copied += 1
    
    print(f"   ✅ 从 {src_dir.name} 复制完成")

print(f"\n   总计复制: {total_copied} 个文件")

# 3. 验证
print(f"\n4. 验证新标签")
from collections import Counter

txt_files = list(label_dir.glob("*.txt"))
class_counts = Counter()
max_class_id = 0

for txt_file in txt_files[:500]:  # 检查前500个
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

print(f"   检查的文件数: {min(500, len(txt_files))}")
print(f"   类别ID: {sorted(class_counts.keys())}")
print(f"   最大class_id: {max_class_id}")

if max_class_id < 8:
    print(f"\n   ✅ 所有类别ID正确 (< 8)")
else:
    print(f"\n   ❌ 仍有无效class_id!")

# 4. 删除缓存
print(f"\n5. 删除缓存文件")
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
    else:
        print(f"   ⏭️  不存在: {cache_file}")

print(f"\n" + "="*80)
print("✅ 完成！现在可以重新训练")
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

