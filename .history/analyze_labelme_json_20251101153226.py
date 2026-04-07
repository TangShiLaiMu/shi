#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析LabelMe格式的JSON文件，统计所有使用的label
"""

import json
from pathlib import Path
from collections import Counter

print("="*80)
print("🔍 分析LabelMe JSON文件中的所有label")
print("="*80)

json_dir = Path("F:/PPE1/calibration_dataset/train/labels")

if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    exit(1)

json_files = list(json_dir.glob("*.json"))
print(f"\n📂 JSON文件数量: {len(json_files)}")
print("-"*80)

# 统计所有label
all_labels = []
label_files = {}  # 记录每个label出现在哪些文件中

for json_file in json_files:
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'shapes' in data:
            for shape in data['shapes']:
                label = shape.get('label', '')
                if label:
                    all_labels.append(label)
                    if label not in label_files:
                        label_files[label] = []
                    label_files[label].append(json_file.name)
    except Exception as e:
        print(f"⚠️  读取失败 {json_file.name}: {e}")
        continue

# 统计结果
label_counter = Counter(all_labels)

print(f"\n📊 Label统计结果:")
print("-"*80)
print(f"总标注数: {len(all_labels)}")
print(f"不同label数量: {len(label_counter)}")

print(f"\n所有使用的label (按频率排序):")
for i, (label, count) in enumerate(label_counter.most_common(), 1):
    percentage = count / len(all_labels) * 100
    print(f"  {i:2d}. '{label}': {count:6d} ({percentage:5.2f}%)")

# 显示label的大小写变体
print(f"\n\n🔍 检查label的大小写变体:")
print("-"*80)
label_lower = {}
for label in label_counter.keys():
    lower = label.lower()
    if lower not in label_lower:
        label_lower[lower] = []
    label_lower[lower].append(label)

has_variants = False
for lower, variants in label_lower.items():
    if len(variants) > 1:
        has_variants = True
        print(f"  '{lower}' 有 {len(variants)} 个变体:")
        for v in variants:
            print(f"    - '{v}': {label_counter[v]} 个")

if not has_variants:
    print("  ✅ 没有大小写变体")

# 分析问题
print("\n\n" + "="*80)
print("📋 问题根源分析")
print("="*80)

unique_labels_lower = len(set(l.lower() for l in label_counter.keys()))

print(f"""
JSON统计结果：
  - JSON中定义的label数量: {len(label_counter)} 个
  - 去除大小写后的唯一label: {unique_labels_lower} 个
  - safe.yaml中的nc: 14

问题根源：
  
  情况A: 标签转换脚本预留了更多类别
    → JSON中有{len(label_counter)}个label
    → 但转换脚本设置了14个类别位置（可能为了未来扩展）
    → 实际转换时只映射了2个（person, helmet）
  
  情况B: 转换脚本有类别映射表
    → 原始JSON有{len(label_counter)}个label
    → 转换脚本将它们映射到class_id 0-13
    → 但某些class_id没有对应的数据
  
  情况C: 数据集包含多个子集
    → 训练集只用了2个类别
    → 但完整数据集（train+val+test）共14个类别

解决方案：

  方案1: 修改nc=2 (如果只需要这2个类别) ⭐推荐
    - 修改 safe.yaml: nc=2, names=['person', 'helmet']
    - 优点：训练快，收敛快
  
  方案2: 重新转换标签，包含所有{len(label_counter)}个类别
    - 需要修改标签转换脚本
    - 重新生成.txt标签文件
  
  方案3: 保持nc=14 (如果确实需要14个类别)
    - 接受30轮慢收敛
    - 或使用优化的损失函数
""")

# 检查转换脚本
print("\n" + "="*80)
print("🔍 建议检查标签转换脚本")
print("="*80)

scripts = [
    "XML2TXT.py",
    "json2yolo.py", 
    "convert_labels.py",
    "labelme2yolo.py"
]

for script in scripts:
    if Path(script).exists():
        print(f"  ✅ 找到: {script}")
        print(f"     建议打开查看类别映射规则")
    else:
        print(f"  ⚠️  未找到: {script}")

print("\n💡 提示：查找包含 'class' 或 'category' 或 'label' 映射的Python文件")
print("="*80)


# -*- coding: utf-8 -*-
"""
分析LabelMe格式的JSON文件，统计所有使用的label
"""

import json
from pathlib import Path
from collections import Counter

print("="*80)
print("🔍 分析LabelMe JSON文件中的所有label")
print("="*80)

json_dir = Path("F:/PPE1/calibration_dataset/train/labels")

if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    exit(1)

json_files = list(json_dir.glob("*.json"))
print(f"\n📂 JSON文件数量: {len(json_files)}")
print("-"*80)

# 统计所有label
all_labels = []
label_files = {}  # 记录每个label出现在哪些文件中

for json_file in json_files:
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'shapes' in data:
            for shape in data['shapes']:
                label = shape.get('label', '')
                if label:
                    all_labels.append(label)
                    if label not in label_files:
                        label_files[label] = []
                    label_files[label].append(json_file.name)
    except Exception as e:
        print(f"⚠️  读取失败 {json_file.name}: {e}")
        continue

# 统计结果
label_counter = Counter(all_labels)

print(f"\n📊 Label统计结果:")
print("-"*80)
print(f"总标注数: {len(all_labels)}")
print(f"不同label数量: {len(label_counter)}")

print(f"\n所有使用的label (按频率排序):")
for i, (label, count) in enumerate(label_counter.most_common(), 1):
    percentage = count / len(all_labels) * 100
    print(f"  {i:2d}. '{label}': {count:6d} ({percentage:5.2f}%)")

# 显示label的大小写变体
print(f"\n\n🔍 检查label的大小写变体:")
print("-"*80)
label_lower = {}
for label in label_counter.keys():
    lower = label.lower()
    if lower not in label_lower:
        label_lower[lower] = []
    label_lower[lower].append(label)

has_variants = False
for lower, variants in label_lower.items():
    if len(variants) > 1:
        has_variants = True
        print(f"  '{lower}' 有 {len(variants)} 个变体:")
        for v in variants:
            print(f"    - '{v}': {label_counter[v]} 个")

if not has_variants:
    print("  ✅ 没有大小写变体")

# 分析问题
print("\n\n" + "="*80)
print("📋 问题根源分析")
print("="*80)

unique_labels_lower = len(set(l.lower() for l in label_counter.keys()))

print(f"""
JSON统计结果：
  - JSON中定义的label数量: {len(label_counter)} 个
  - 去除大小写后的唯一label: {unique_labels_lower} 个
  - safe.yaml中的nc: 14

问题根源：
  
  情况A: 标签转换脚本预留了更多类别
    → JSON中有{len(label_counter)}个label
    → 但转换脚本设置了14个类别位置（可能为了未来扩展）
    → 实际转换时只映射了2个（person, helmet）
  
  情况B: 转换脚本有类别映射表
    → 原始JSON有{len(label_counter)}个label
    → 转换脚本将它们映射到class_id 0-13
    → 但某些class_id没有对应的数据
  
  情况C: 数据集包含多个子集
    → 训练集只用了2个类别
    → 但完整数据集（train+val+test）共14个类别

解决方案：

  方案1: 修改nc=2 (如果只需要这2个类别) ⭐推荐
    - 修改 safe.yaml: nc=2, names=['person', 'helmet']
    - 优点：训练快，收敛快
  
  方案2: 重新转换标签，包含所有{len(label_counter)}个类别
    - 需要修改标签转换脚本
    - 重新生成.txt标签文件
  
  方案3: 保持nc=14 (如果确实需要14个类别)
    - 接受30轮慢收敛
    - 或使用优化的损失函数
""")

# 检查转换脚本
print("\n" + "="*80)
print("🔍 建议检查标签转换脚本")
print("="*80)

scripts = [
    "XML2TXT.py",
    "json2yolo.py", 
    "convert_labels.py",
    "labelme2yolo.py"
]

for script in scripts:
    if Path(script).exists():
        print(f"  ✅ 找到: {script}")
        print(f"     建议打开查看类别映射规则")
    else:
        print(f"  ⚠️  未找到: {script}")

print("\n💡 提示：查找包含 'class' 或 'category' 或 'label' 映射的Python文件")
print("="*80)

