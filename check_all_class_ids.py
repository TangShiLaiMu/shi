#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查数据集中所有使用的类别ID
"""

from pathlib import Path
from collections import Counter

label_dir = Path("datasets/labels")
label_files = list(label_dir.glob("*.txt"))

print("="*80)
print("📊 检查数据集中的类别ID分布")
print("="*80)

class_ids = []
invalid_labels = []

for label_file in label_files[:1000]:  # 检查前1000个文件
    try:
        with open(label_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts or len(parts) < 5:
                    continue
                
                try:
                    cls_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    
                    class_ids.append(cls_id)
                    
                    # 检查异常值
                    if cls_id >= 14 or cls_id < 0:
                        invalid_labels.append(f"{label_file.name}:{line_num} class_id={cls_id}")
                    
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                        invalid_labels.append(f"{label_file.name}:{line_num} coords out of range")
                        
                except ValueError as e:
                    invalid_labels.append(f"{label_file.name}:{line_num} parse error: {e}")
    except Exception as e:
        print(f"⚠️  无法读取 {label_file.name}: {e}")

# 统计
class_counter = Counter(class_ids)

print(f"\n📈 类别ID统计 (检查了 {len([f for f in label_files[:1000]])} 个文件):")
print("-"*80)
for cls_id in sorted(class_counter.keys()):
    count = class_counter[cls_id]
    print(f"  class_id {cls_id:2d}: {count:6d} 个目标")

print(f"\n📊 总结:")
print("-"*80)
print(f"  总目标数: {len(class_ids)}")
print(f"  使用的类别数: {len(class_counter)}")
print(f"  类别ID范围: {min(class_ids)} ~ {max(class_ids)}")
print(f"  配置的nc: 14")

if max(class_ids) >= 14:
    print(f"\n❌ 严重问题: 最大class_id ({max(class_ids)}) >= nc (14)")
    print(f"   这会导致cls_loss异常高！")
else:
    print(f"\n✅ class_id范围正常 (< 14)")

if invalid_labels:
    print(f"\n❌ 发现 {len(invalid_labels)} 个无效标签:")
    for label in invalid_labels[:10]:
        print(f"  {label}")
else:
    print(f"\n✅ 检查的标签都有效")

# 检查是否nc设置过大
if len(class_counter) < 14:
    print(f"\n⚠️  注意: 实际只使用了 {len(class_counter)} 个类别，但nc设置为14")
    print(f"   建议修改 safe.yaml:")
    print(f"   nc: {max(class_ids) + 1}")

print("="*80)

