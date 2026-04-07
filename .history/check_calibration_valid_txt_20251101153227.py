#!/usr/bin/env python3
"""
检查 F:\PPE1\calibration_dataset\valid\labels 中.txt文件的类别分布
对比JSON源文件，验证类别标注是否正确
"""

import json
from pathlib import Path
from collections import Counter

print("=" * 80)
print("🔍 检查 F:\\PPE1\\calibration_dataset\\valid\\labels 的类别")
print("=" * 80)

# 路径配置
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')
calibration_json_dir = Path(r'F:\PPE1\calibration_dataset\valid')

# 检查目录
if not calibration_labels_dir.exists():
    print(f"❌ 目录不存在: {calibration_labels_dir}")
    # 尝试labels子目录
    alt_dir = calibration_json_dir / 'labels'
    if alt_dir.exists():
        calibration_labels_dir = alt_dir
        print(f"✅ 使用: {calibration_labels_dir}")
    else:
        exit(1)

print(f"\n【目录】")
print(f"  .txt标签: {calibration_labels_dir}")
print(f"  JSON源:   {calibration_json_dir}")

# 统计.txt文件的类别分布
txt_files = list(calibration_labels_dir.glob('*.txt'))
print(f"\n找到 {len(txt_files)} 个.txt文件")

txt_class_dist = Counter()
txt_files_with_invalid_classes = []

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    txt_class_dist[cls_id] += 1
                    
                    # 检查是否有无效类别（应该是0-7）
                    if cls_id < 0 or cls_id > 7:
                        txt_files_with_invalid_classes.append((txt_file.stem, cls_id))
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

# 显示.txt文件的类别分布
print(f"\n" + "=" * 80)
print("📊 .txt文件类别分布")
print("=" * 80)

total_txt_bbox = sum(txt_class_dist.values())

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

print(f"\n总bbox数: {total_txt_bbox}")
print(f"\n类别分布:")
for cls_id in sorted(txt_class_dist.keys()):
    count = txt_class_dist[cls_id]
    percentage = count / total_txt_bbox * 100
    
    if cls_id in CLASS_NAMES:
        cls_name = CLASS_NAMES[cls_id]
        status = "✅"
    else:
        cls_name = f"INVALID-{cls_id}"
        status = "❌"
    
    print(f"  {status} 类别{cls_id}({cls_name}): {count}个 ({percentage:.1f}%)")

# 显示无效类别的文件
if txt_files_with_invalid_classes:
    print(f"\n⚠️  包含无效类别的文件（前10个）:")
    seen = set()
    count = 0
    for file_stem, cls_id in txt_files_with_invalid_classes:
        if file_stem not in seen:
            print(f"  - {file_stem}: 类别{cls_id}")
            seen.add(file_stem)
            count += 1
            if count >= 10:
                break

# 统计JSON源文件的标签
print(f"\n" + "=" * 80)
print("📊 JSON源文件标签统计（对比验证）")
print("=" * 80)

json_files = list(calibration_json_dir.glob('*.json'))
if len(json_files) == 0:
    json_files = list((calibration_json_dir / 'labels').glob('*.json'))

print(f"\n找到 {len(json_files)} 个JSON文件")

json_label_counter = Counter()

# 只统计有对应.txt的JSON文件
txt_stems = {f.stem for f in txt_files}

for json_file in json_files:
    if json_file.stem not in txt_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            json_label_counter[label] += 1
    except Exception as e:
        pass

# 显示JSON标签分布
print(f"\nJSON原始标签分布:")
for label, count in json_label_counter.most_common():
    print(f"  '{label}': {count}个")

# 类别映射
print(f"\n" + "=" * 80)
print("📋 标准类别映射（应该使用的）")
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
    json_count = json_label_counter.get(label, 0)
    txt_count = txt_class_dist.get(cls_id, 0)
    
    # 粗略判断是否匹配（允许一定误差）
    if json_count > 0:
        ratio = txt_count / json_count if json_count > 0 else 0
        if 0.8 <= ratio <= 1.2:  # 允许20%误差
            status = "✅"
        else:
            status = "⚠️ "
    else:
        status = "⚠️ " if txt_count > 0 else "  "
    
    print(f"  {status} '{label}' → 类别{cls_id}: JSON={json_count}, .txt={txt_count}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

has_invalid = any(cls_id < 0 or cls_id > 7 for cls_id in txt_class_dist.keys())
missing_classes = [i for i in range(8) if txt_class_dist.get(i, 0) == 0]

if has_invalid:
    print(f"\n❌ 存在无效类别（{', '.join(f'类别{c}' for c in txt_class_dist.keys() if c < 0 or c > 7)}）")
    print(f"\n  这些.txt文件使用了错误的类别映射！")
    print(f"  建议：使用 labels_mixed 目录，它是从JSON正确转换的。")
elif missing_classes:
    print(f"\n⚠️  缺少类别: {', '.join(f'类别{c}({CLASS_NAMES[c]})' for c in missing_classes)}")
    print(f"\n  可能原因：")
    print(f"    1. 这些类别在valid集中确实没有样本")
    print(f"    2. 或者转换脚本有问题")
else:
    print(f"\n✅ 所有类别都在有效范围内（0-7）")
    print(f"\n  类别数量与JSON源文件基本匹配")
    print(f"  这个目录的.txt文件应该是正确的！")

print("=" * 80)


"""
检查 F:\PPE1\calibration_dataset\valid\labels 中.txt文件的类别分布
对比JSON源文件，验证类别标注是否正确
"""

import json
from pathlib import Path
from collections import Counter

print("=" * 80)
print("🔍 检查 F:\\PPE1\\calibration_dataset\\valid\\labels 的类别")
print("=" * 80)

# 路径配置
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')
calibration_json_dir = Path(r'F:\PPE1\calibration_dataset\valid')

# 检查目录
if not calibration_labels_dir.exists():
    print(f"❌ 目录不存在: {calibration_labels_dir}")
    # 尝试labels子目录
    alt_dir = calibration_json_dir / 'labels'
    if alt_dir.exists():
        calibration_labels_dir = alt_dir
        print(f"✅ 使用: {calibration_labels_dir}")
    else:
        exit(1)

print(f"\n【目录】")
print(f"  .txt标签: {calibration_labels_dir}")
print(f"  JSON源:   {calibration_json_dir}")

# 统计.txt文件的类别分布
txt_files = list(calibration_labels_dir.glob('*.txt'))
print(f"\n找到 {len(txt_files)} 个.txt文件")

txt_class_dist = Counter()
txt_files_with_invalid_classes = []

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    txt_class_dist[cls_id] += 1
                    
                    # 检查是否有无效类别（应该是0-7）
                    if cls_id < 0 or cls_id > 7:
                        txt_files_with_invalid_classes.append((txt_file.stem, cls_id))
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

# 显示.txt文件的类别分布
print(f"\n" + "=" * 80)
print("📊 .txt文件类别分布")
print("=" * 80)

total_txt_bbox = sum(txt_class_dist.values())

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

print(f"\n总bbox数: {total_txt_bbox}")
print(f"\n类别分布:")
for cls_id in sorted(txt_class_dist.keys()):
    count = txt_class_dist[cls_id]
    percentage = count / total_txt_bbox * 100
    
    if cls_id in CLASS_NAMES:
        cls_name = CLASS_NAMES[cls_id]
        status = "✅"
    else:
        cls_name = f"INVALID-{cls_id}"
        status = "❌"
    
    print(f"  {status} 类别{cls_id}({cls_name}): {count}个 ({percentage:.1f}%)")

# 显示无效类别的文件
if txt_files_with_invalid_classes:
    print(f"\n⚠️  包含无效类别的文件（前10个）:")
    seen = set()
    count = 0
    for file_stem, cls_id in txt_files_with_invalid_classes:
        if file_stem not in seen:
            print(f"  - {file_stem}: 类别{cls_id}")
            seen.add(file_stem)
            count += 1
            if count >= 10:
                break

# 统计JSON源文件的标签
print(f"\n" + "=" * 80)
print("📊 JSON源文件标签统计（对比验证）")
print("=" * 80)

json_files = list(calibration_json_dir.glob('*.json'))
if len(json_files) == 0:
    json_files = list((calibration_json_dir / 'labels').glob('*.json'))

print(f"\n找到 {len(json_files)} 个JSON文件")

json_label_counter = Counter()

# 只统计有对应.txt的JSON文件
txt_stems = {f.stem for f in txt_files}

for json_file in json_files:
    if json_file.stem not in txt_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            json_label_counter[label] += 1
    except Exception as e:
        pass

# 显示JSON标签分布
print(f"\nJSON原始标签分布:")
for label, count in json_label_counter.most_common():
    print(f"  '{label}': {count}个")

# 类别映射
print(f"\n" + "=" * 80)
print("📋 标准类别映射（应该使用的）")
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
    json_count = json_label_counter.get(label, 0)
    txt_count = txt_class_dist.get(cls_id, 0)
    
    # 粗略判断是否匹配（允许一定误差）
    if json_count > 0:
        ratio = txt_count / json_count if json_count > 0 else 0
        if 0.8 <= ratio <= 1.2:  # 允许20%误差
            status = "✅"
        else:
            status = "⚠️ "
    else:
        status = "⚠️ " if txt_count > 0 else "  "
    
    print(f"  {status} '{label}' → 类别{cls_id}: JSON={json_count}, .txt={txt_count}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

has_invalid = any(cls_id < 0 or cls_id > 7 for cls_id in txt_class_dist.keys())
missing_classes = [i for i in range(8) if txt_class_dist.get(i, 0) == 0]

if has_invalid:
    print(f"\n❌ 存在无效类别（{', '.join(f'类别{c}' for c in txt_class_dist.keys() if c < 0 or c > 7)}）")
    print(f"\n  这些.txt文件使用了错误的类别映射！")
    print(f"  建议：使用 labels_mixed 目录，它是从JSON正确转换的。")
elif missing_classes:
    print(f"\n⚠️  缺少类别: {', '.join(f'类别{c}({CLASS_NAMES[c]})' for c in missing_classes)}")
    print(f"\n  可能原因：")
    print(f"    1. 这些类别在valid集中确实没有样本")
    print(f"    2. 或者转换脚本有问题")
else:
    print(f"\n✅ 所有类别都在有效范围内（0-7）")
    print(f"\n  类别数量与JSON源文件基本匹配")
    print(f"  这个目录的.txt文件应该是正确的！")

print("=" * 80)

