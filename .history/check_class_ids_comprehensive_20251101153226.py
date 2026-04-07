#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全面检查所有标签的class_id
"""

from pathlib import Path
from collections import Counter
from tqdm import tqdm

print("="*80)
print("🔍 检查所有标签的class_id")
print("="*80)

# 1. 检查本地labels
local_labels_dir = Path("datasets/labels")
print(f"\n1. 检查本地标签: {local_labels_dir}")

txt_files = list(local_labels_dir.glob("*.txt"))
print(f"   .txt文件数: {len(txt_files)}")

class_counts = Counter()
invalid_files = []
max_class_id = -1

for txt_file in tqdm(txt_files, desc="   扫描"):
    with open(txt_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    class_counts[cls_id] += 1
                    if cls_id > max_class_id:
                        max_class_id = cls_id
                    if cls_id >= 8:
                        invalid_files.append((txt_file.name, line_num, cls_id))
                except ValueError as e:
                    print(f"   ⚠️  {txt_file.name}:{line_num} 解析错误: {e}")

print(f"\n   类别分布:")
for cls_id in sorted(class_counts.keys()):
    print(f"      class_{cls_id}: {class_counts[cls_id]:,} 个目标")

print(f"\n   最大class_id: {max_class_id}")

if invalid_files:
    print(f"\n   ❌ 发现 {len(invalid_files)} 个无效标签（class_id >= 8）:")
    for fname, line, cls in invalid_files[:10]:
        print(f"      {fname}:{line} -> class_id={cls}")
    if len(invalid_files) > 10:
        print(f"      ... 还有 {len(invalid_files)-10} 个")
else:
    print(f"\n   ✅ 所有class_id都在[0, 7]范围内")

# 2. 检查远程labels
print(f"\n2. 检查远程标签: F:/PPE1/calibration_dataset/")

for split in ['train', 'valid']:
    remote_dir = Path(f"F:/PPE1/calibration_dataset/{split}/labels")
    if not remote_dir.exists():
        print(f"   ⏭️  {split} 目录不存在")
        continue
    
    txt_files = list(remote_dir.glob("*.txt"))
    print(f"\n   {split}: {len(txt_files)} 个.txt文件")
    
    class_counts = Counter()
    invalid_files = []
    max_class_id = -1
    
    for txt_file in tqdm(txt_files, desc=f"   扫描{split}"):
        with open(txt_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        if cls_id > max_class_id:
                            max_class_id = cls_id
                        if cls_id >= 8:
                            invalid_files.append((txt_file.name, line_num, cls_id))
                    except ValueError:
                        pass
    
    print(f"      类别分布: {sorted(class_counts.keys())}")
    print(f"      最大class_id: {max_class_id}")
    
    if invalid_files:
        print(f"      ❌ 发现 {len(invalid_files)} 个无效标签:")
        for fname, line, cls in invalid_files[:5]:
            print(f"         {fname}:{line} -> class_id={cls}")
    else:
        print(f"      ✅ 所有class_id正常")

print("\n" + "="*80)


# -*- coding: utf-8 -*-
"""
全面检查所有标签的class_id
"""

from pathlib import Path
from collections import Counter
from tqdm import tqdm

print("="*80)
print("🔍 检查所有标签的class_id")
print("="*80)

# 1. 检查本地labels
local_labels_dir = Path("datasets/labels")
print(f"\n1. 检查本地标签: {local_labels_dir}")

txt_files = list(local_labels_dir.glob("*.txt"))
print(f"   .txt文件数: {len(txt_files)}")

class_counts = Counter()
invalid_files = []
max_class_id = -1

for txt_file in tqdm(txt_files, desc="   扫描"):
    with open(txt_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    class_counts[cls_id] += 1
                    if cls_id > max_class_id:
                        max_class_id = cls_id
                    if cls_id >= 8:
                        invalid_files.append((txt_file.name, line_num, cls_id))
                except ValueError as e:
                    print(f"   ⚠️  {txt_file.name}:{line_num} 解析错误: {e}")

print(f"\n   类别分布:")
for cls_id in sorted(class_counts.keys()):
    print(f"      class_{cls_id}: {class_counts[cls_id]:,} 个目标")

print(f"\n   最大class_id: {max_class_id}")

if invalid_files:
    print(f"\n   ❌ 发现 {len(invalid_files)} 个无效标签（class_id >= 8）:")
    for fname, line, cls in invalid_files[:10]:
        print(f"      {fname}:{line} -> class_id={cls}")
    if len(invalid_files) > 10:
        print(f"      ... 还有 {len(invalid_files)-10} 个")
else:
    print(f"\n   ✅ 所有class_id都在[0, 7]范围内")

# 2. 检查远程labels
print(f"\n2. 检查远程标签: F:/PPE1/calibration_dataset/")

for split in ['train', 'valid']:
    remote_dir = Path(f"F:/PPE1/calibration_dataset/{split}/labels")
    if not remote_dir.exists():
        print(f"   ⏭️  {split} 目录不存在")
        continue
    
    txt_files = list(remote_dir.glob("*.txt"))
    print(f"\n   {split}: {len(txt_files)} 个.txt文件")
    
    class_counts = Counter()
    invalid_files = []
    max_class_id = -1
    
    for txt_file in tqdm(txt_files, desc=f"   扫描{split}"):
        with open(txt_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        if cls_id > max_class_id:
                            max_class_id = cls_id
                        if cls_id >= 8:
                            invalid_files.append((txt_file.name, line_num, cls_id))
                    except ValueError:
                        pass
    
    print(f"      类别分布: {sorted(class_counts.keys())}")
    print(f"      最大class_id: {max_class_id}")
    
    if invalid_files:
        print(f"      ❌ 发现 {len(invalid_files)} 个无效标签:")
        for fname, line, cls in invalid_files[:5]:
            print(f"         {fname}:{line} -> class_id={cls}")
    else:
        print(f"      ✅ 所有class_id正常")

print("\n" + "="*80)

