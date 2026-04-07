#!/usr/bin/env python3
"""
验证JSON文件中的实际类别标注
"""

import json
from pathlib import Path
from collections import Counter

print("=" * 80)
print("🔍 验证Valid数据集JSON标注")
print("=" * 80)

# JSON目录
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')

# 检查目录
if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    exit(1)

# 扫描JSON文件
json_files = list(json_dir.glob('*.json'))
print(f"\n找到 {len(json_files)} 个JSON文件")

if len(json_files) == 0:
    # 检查labels子目录
    json_dir_labels = json_dir / 'labels'
    if json_dir_labels.exists():
        json_files = list(json_dir_labels.glob('*.json'))
        print(f"在labels子目录找到 {len(json_files)} 个JSON文件")

# 统计原始标签
raw_label_counter = Counter()
file_count = 0

print("\n正在分析JSON标注...")

for json_file in json_files[:20]:  # 先看前20个
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            raw_label_counter[label] += 1
        
        file_count += 1
    except Exception as e:
        print(f"⚠️  读取失败: {json_file.name} - {e}")

# 显示结果
print(f"\n" + "=" * 80)
print(f"📊 JSON原始标签统计（前{file_count}个文件）")
print("=" * 80)

for label, count in raw_label_counter.most_common():
    print(f"  '{label}': {count}个")

# 显示类别映射
print(f"\n" + "=" * 80)
print("📋 当前使用的类别映射")
print("=" * 80)

CLASS_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

print("\nJSON标签 → YOLO类别ID:")
for label, cls_id in CLASS_MAPPING.items():
    json_count = raw_label_counter.get(label, 0)
    status = "✅" if json_count > 0 else "⚠️ "
    print(f"  {status} '{label}' → 类别{cls_id} ({json_count}个实例)")

# 检查未映射的标签
unmapped = set(raw_label_counter.keys()) - set(CLASS_MAPPING.keys())
if unmapped:
    print(f"\n⚠️  未映射的标签:")
    for label in unmapped:
        print(f"  - '{label}' ({raw_label_counter[label]}个)")

print("=" * 80)


"""
验证JSON文件中的实际类别标注
"""

import json
from pathlib import Path
from collections import Counter

print("=" * 80)
print("🔍 验证Valid数据集JSON标注")
print("=" * 80)

# JSON目录
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')

# 检查目录
if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    exit(1)

# 扫描JSON文件
json_files = list(json_dir.glob('*.json'))
print(f"\n找到 {len(json_files)} 个JSON文件")

if len(json_files) == 0:
    # 检查labels子目录
    json_dir_labels = json_dir / 'labels'
    if json_dir_labels.exists():
        json_files = list(json_dir_labels.glob('*.json'))
        print(f"在labels子目录找到 {len(json_files)} 个JSON文件")

# 统计原始标签
raw_label_counter = Counter()
file_count = 0

print("\n正在分析JSON标注...")

for json_file in json_files[:20]:  # 先看前20个
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            raw_label_counter[label] += 1
        
        file_count += 1
    except Exception as e:
        print(f"⚠️  读取失败: {json_file.name} - {e}")

# 显示结果
print(f"\n" + "=" * 80)
print(f"📊 JSON原始标签统计（前{file_count}个文件）")
print("=" * 80)

for label, count in raw_label_counter.most_common():
    print(f"  '{label}': {count}个")

# 显示类别映射
print(f"\n" + "=" * 80)
print("📋 当前使用的类别映射")
print("=" * 80)

CLASS_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

print("\nJSON标签 → YOLO类别ID:")
for label, cls_id in CLASS_MAPPING.items():
    json_count = raw_label_counter.get(label, 0)
    status = "✅" if json_count > 0 else "⚠️ "
    print(f"  {status} '{label}' → 类别{cls_id} ({json_count}个实例)")

# 检查未映射的标签
unmapped = set(raw_label_counter.keys()) - set(CLASS_MAPPING.keys())
if unmapped:
    print(f"\n⚠️  未映射的标签:")
    for label in unmapped:
        print(f"  - '{label}' ({raw_label_counter[label]}个)")

print("=" * 80)

