#!/usr/bin/env python3
"""
统计所有训练集的bbox类别分布
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("📊 统计所有训练集bbox")
print("=" * 80)

label_dir = Path('/root/autodl-tmp/calibration_dataset/train/labels')
label_files = list(label_dir.glob('*.txt'))

print(f"总文件数: {len(label_files)}")

class_distribution = defaultdict(int)
total_bboxes = 0
empty_files = 0

for label_file in label_files:
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            empty_files += 1
            continue
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                class_distribution[cls_id] += 1
                total_bboxes += 1
                
    except Exception as e:
        print(f"⚠️  读取失败: {label_file.name} - {e}")

print(f"\n✅ 扫描完成")
print(f"  总文件: {len(label_files)}")
print(f"  空文件: {empty_files}")
print(f"  总bbox: {total_bboxes}")
print(f"  平均bbox/图: {total_bboxes/(len(label_files)-empty_files) if (len(label_files)-empty_files) > 0 else 0:.2f}")

print(f"\n【类别分布】")
for cls_id in range(8):
    count = class_distribution.get(cls_id, 0)
    percentage = count / total_bboxes * 100 if total_bboxes > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n【问题分析】")
missing_classes = [i for i in range(8) if class_distribution.get(i, 0) == 0]
if missing_classes:
    print(f"⚠️  缺失类别: {missing_classes}")
else:
    print(f"✅ 所有8个类别都存在")

rare_classes = [i for i in range(8) if 0 < class_distribution.get(i, 0) < 10]
if rare_classes:
    print(f"⚠️  极少样本类别(<10个): {rare_classes}")
    for cls_id in rare_classes:
        print(f"    类别{cls_id}: {class_distribution[cls_id]}个")

print("\n" + "=" * 80)

