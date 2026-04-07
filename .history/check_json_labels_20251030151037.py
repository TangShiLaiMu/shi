#!/usr/bin/env python3
"""
检查原始JSON标注文件的类别分布
"""

import json
from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("📊 检查原始JSON标注文件")
print("=" * 80)

# 读取JSON文件列表
json_dir = Path('/root/autodl-tmp/calibration_dataset/train/json')

if not json_dir.exists():
    print(f"❌ JSON目录不存在: {json_dir}")
    # 尝试其他可能的路径
    alternative_paths = [
        Path('/root/autodl-tmp/calibration_dataset/train/labels_json'),
        Path('/root/autodl-tmp/calibration_dataset/train'),
    ]
    for alt_path in alternative_paths:
        if (alt_path / '*.json').exists() or list(alt_path.glob('*.json')):
            json_dir = alt_path
            print(f"✅ 找到JSON文件: {json_dir}")
            break
    else:
        print("❌ 未找到任何JSON文件")
        exit(1)

json_files = list(json_dir.glob('*.json'))
print(f"\n正在扫描 {len(json_files)} 个JSON文件...")

label_distribution = defaultdict(int)
total_objects = 0
files_with_labels = 0

for json_file in json_files[:500]:  # 只检查前500个
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        shapes = data.get('shapes', [])
        if shapes:
            files_with_labels += 1
            
        for shape in shapes:
            label = shape.get('label', '')
            label_distribution[label] += 1
            total_objects += 1
            
    except Exception as e:
        print(f"⚠️  读取失败: {json_file.name} - {e}")

print(f"\n✅ 扫描完成")
print(f"  文件数: {len(json_files[:500])}")
print(f"  有标注的文件: {files_with_labels}")
print(f"  总目标数: {total_objects}")

print(f"\n【原始JSON标签分布】")
for label, count in sorted(label_distribution.items(), key=lambda x: -x[1]):
    print(f"  '{label}': {count}个")

print("\n" + "=" * 80)
print("📝 对比转换后的.txt标签")
print("=" * 80)

# 检查转换后的txt标签
label_dir = Path('/root/autodl-tmp/calibration_dataset/train/labels')
label_files = list(label_dir.glob('*.txt'))

txt_class_distribution = defaultdict(int)
txt_total_objects = 0

print(f"\n正在扫描 {len(label_files)} 个.txt文件...")

for label_file in label_files[:500]:
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                txt_class_distribution[cls_id] += 1
                txt_total_objects += 1
                
    except Exception as e:
        print(f"⚠️  读取失败: {label_file.name} - {e}")

print(f"\n✅ 扫描完成")
print(f"  文件数: {len(label_files[:500])}")
print(f"  总目标数: {txt_total_objects}")

print(f"\n【转换后.txt类别分布】")
for cls_id, count in sorted(txt_class_distribution.items()):
    print(f"  类别{cls_id}: {count}个")

# 对比分析
print("\n" + "=" * 80)
print("🔍 转换问题分析")
print("=" * 80)

if total_objects != txt_total_objects:
    print(f"⚠️  目标数量不匹配！")
    print(f"  原始JSON: {total_objects}个")
    print(f"  转换后TXT: {txt_total_objects}个")
    print(f"  丢失: {total_objects - txt_total_objects}个 ({(total_objects - txt_total_objects)/total_objects*100:.1f}%)")
else:
    print(f"✅ 目标数量匹配：{total_objects}个")

unique_json_labels = len(label_distribution)
unique_txt_classes = len(txt_class_distribution)

print(f"\n类别数量：")
print(f"  原始JSON: {unique_json_labels}个不同标签")
print(f"  转换后TXT: {unique_txt_classes}个不同类别")

if unique_json_labels > unique_txt_classes:
    print(f"⚠️  有 {unique_json_labels - unique_txt_classes} 个类别在转换时丢失！")
    
print("\n" + "=" * 80)

