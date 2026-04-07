#!/usr/bin/env python3
"""
检查F:\PPE1\calibration_dataset\valid中.txt文件的类别标注是否正确
对比三个来源：JSON原始标注、.txt文件（如果存在）、labels_mixed生成的.txt
"""

import json
from pathlib import Path
from collections import Counter, defaultdict

print("=" * 80)
print("🔍 检查Calibration Valid数据集标注一致性")
print("=" * 80)

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

# 反向映射（JSON标签 → 类别ID）
LABEL_TO_CLASS = {v: k for k, v in CLASS_NAMES.items()}

def format_class(class_id):
    """格式化类别显示"""
    name = CLASS_NAMES.get(class_id, f'Unknown-{class_id}')
    return f"{class_id}({name})"

# 路径配置
base_dir = Path(r'F:\PPE1\calibration_dataset\valid')
labels_subdir = base_dir / 'labels'  # 可能的labels子目录
mixed_dir = base_dir.parent / 'valid' / 'labels_mixed'  # 或者在同级

# 检查可能的mixed目录位置
possible_mixed_dirs = [
    base_dir / 'labels_mixed',
    base_dir / 'label_mixed',
    base_dir.parent / 'valid' / 'labels_mixed',
]

mixed_dir = None
for possible_dir in possible_mixed_dirs:
    if possible_dir.exists():
        mixed_dir = possible_dir
        break

print(f"\n【目录检查】")
print(f"  基础目录: {base_dir}")
print(f"  是否存在: {'✅' if base_dir.exists() else '❌'}")

if not base_dir.exists():
    print(f"\n❌ 基础目录不存在！")
    exit(1)

# 检查各种文件类型
json_files = list(base_dir.glob('*.json'))
if not json_files:
    json_files = list(labels_subdir.glob('*.json')) if labels_subdir.exists() else []

txt_in_base = list(base_dir.glob('*.txt'))
txt_in_labels = list(labels_subdir.glob('*.txt')) if labels_subdir.exists() else []

print(f"\n【文件统计】")
print(f"  JSON文件: {len(json_files)}个 (在 {base_dir if len(list(base_dir.glob('*.json'))) > 0 else labels_subdir})")
print(f"  .txt文件 (base_dir): {len(txt_in_base)}个")
print(f"  .txt文件 (labels子目录): {len(txt_in_labels)}个")

if mixed_dir:
    txt_in_mixed = list(mixed_dir.glob('*.txt'))
    print(f"  .txt文件 (labels_mixed): {len(txt_in_mixed)}个 (在 {mixed_dir})")
else:
    print(f"  ⚠️  未找到labels_mixed目录")

# ========================================================================
# 第一步：分析JSON原始标注
# ========================================================================
print(f"\n" + "=" * 80)
print("📊 第一步：分析JSON原始标注")
print("=" * 80)

json_class_counter = Counter()
json_label_counter = Counter()
json_file_count = 0

for json_file in json_files[:100]:  # 分析前100个
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            json_label_counter[label] += 1
            
            # 映射到类别ID
            class_id = LABEL_TO_CLASS.get(label, -1)
            if class_id >= 0:
                json_class_counter[class_id] += 1
        
        json_file_count += 1
    except Exception as e:
        pass

total_json = sum(json_class_counter.values())
print(f"\n分析了 {json_file_count} 个JSON文件")
print(f"总bbox数: {total_json}")

print(f"\n【JSON类别分布】")
for cls_id in range(8):
    count = json_class_counter.get(cls_id, 0)
    pct = count / total_json * 100 if total_json > 0 else 0
    status = "✅" if count > 0 else "❌"
    print(f"  {status} {format_class(cls_id):<30} {count:5d} ({pct:5.1f}%)")

# 显示未映射的标签
unmapped = set(json_label_counter.keys()) - set(LABEL_TO_CLASS.keys())
if unmapped:
    print(f"\n⚠️  JSON中未映射的标签:")
    for label in unmapped:
        print(f"  - '{label}' ({json_label_counter[label]}个)")

# ========================================================================
# 第二步：分析base_dir中的.txt文件（如果存在）
# ========================================================================
if txt_in_base:
    print(f"\n" + "=" * 80)
    print("📊 第二步：分析base_dir中的.txt文件")
    print("=" * 80)
    
    base_class_counter = Counter()
    for txt_file in txt_in_base:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        base_class_counter[int(parts[0])] += 1
        except:
            pass
    
    total_base = sum(base_class_counter.values())
    print(f"\n总bbox数: {total_base}")
    
    print(f"\n【base_dir中.txt类别分布】")
    for cls_id in range(8):
        count = base_class_counter.get(cls_id, 0)
        pct = count / total_base * 100 if total_base > 0 else 0
        json_count = json_class_counter.get(cls_id, 0)
        diff = count - json_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        status = "✅" if abs(diff) < 5 else "⚠️ "
        print(f"  {status} {format_class(cls_id):<30} {count:5d} ({pct:5.1f}%)   与JSON差异: {diff_str}")

# ========================================================================
# 第三步：分析labels子目录中的.txt文件（如果存在）
# ========================================================================
if txt_in_labels:
    print(f"\n" + "=" * 80)
    print("📊 第三步：分析labels子目录中的.txt文件")
    print("=" * 80)
    
    labels_class_counter = Counter()
    for txt_file in txt_in_labels:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        labels_class_counter[int(parts[0])] += 1
        except:
            pass
    
    total_labels = sum(labels_class_counter.values())
    print(f"\n总bbox数: {total_labels}")
    
    print(f"\n【labels子目录中.txt类别分布】")
    for cls_id in range(8):
        count = labels_class_counter.get(cls_id, 0)
        pct = count / total_labels * 100 if total_labels > 0 else 0
        json_count = json_class_counter.get(cls_id, 0)
        diff = count - json_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        status = "✅" if abs(diff) < 5 else "⚠️ "
        print(f"  {status} {format_class(cls_id):<30} {count:5d} ({pct:5.1f}%)   与JSON差异: {diff_str}")

# ========================================================================
# 第四步：分析labels_mixed中的.txt文件（如果存在）
# ========================================================================
if mixed_dir:
    print(f"\n" + "=" * 80)
    print("📊 第四步：分析labels_mixed中的.txt文件")
    print("=" * 80)
    
    mixed_class_counter = Counter()
    txt_in_mixed = list(mixed_dir.glob('*.txt'))
    
    for txt_file in txt_in_mixed:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        mixed_class_counter[int(parts[0])] += 1
        except:
            pass
    
    total_mixed = sum(mixed_class_counter.values())
    print(f"\n总bbox数: {total_mixed}")
    
    print(f"\n【labels_mixed中.txt类别分布】")
    for cls_id in range(8):
        count = mixed_class_counter.get(cls_id, 0)
        pct = count / total_mixed * 100 if total_mixed > 0 else 0
        json_count = json_class_counter.get(cls_id, 0)
        diff = count - json_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        status = "✅" if abs(diff) < 5 else "⚠️ "
        print(f"  {status} {format_class(cls_id):<30} {count:5d} ({pct:5.1f}%)   与JSON差异: {diff_str}")

# ========================================================================
# 结论
# ========================================================================
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if not txt_in_base and not txt_in_labels:
    print(f"\n✅ base_dir中没有.txt文件")
    print(f"   这是正常的，.txt文件应该在labels_mixed目录中")
    if mixed_dir:
        print(f"\n✅ 推荐使用: {mixed_dir}")
else:
    print(f"\n⚠️  发现多个.txt文件来源:")
    if txt_in_base:
        print(f"   1. base_dir: {len(txt_in_base)}个文件")
    if txt_in_labels:
        print(f"   2. labels子目录: {len(txt_in_labels)}个文件")
    if mixed_dir:
        print(f"   3. labels_mixed: {len(txt_in_mixed)}个文件")
    
    print(f"\n   建议:")
    print(f"   - 使用labels_mixed目录（从JSON生成，类别映射正确）")
    print(f"   - 忽略或删除base_dir和labels子目录中的.txt文件")

print("=" * 80)

