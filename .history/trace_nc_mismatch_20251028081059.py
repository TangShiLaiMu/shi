#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
追溯nc=14的来源，以及JSON中实际有多少类别
"""

import json
from pathlib import Path
from collections import Counter
import yaml

print("="*80)
print("🔍 追溯nc=14的来源")
print("="*80)

# 1. 检查safe.yaml的配置历史
print("\n📝 1. 检查 safe.yaml 当前配置:")
print("-"*80)
try:
    with open("datasets/safe.yaml", 'r', encoding='utf-8') as f:
        safe_config = yaml.safe_load(f)
    
    print(f"nc: {safe_config.get('nc')}")
    print(f"names数量: {len(safe_config.get('names', []))}")
    print(f"names列表:")
    for i, name in enumerate(safe_config.get('names', [])):
        print(f"  {i}: {name}")
except Exception as e:
    print(f"❌ 无法读取safe.yaml: {e}")

# 2. 检查标签文件中实际使用的类别
print("\n\n📊 2. 检查标签文件中实际使用的类别:")
print("-"*80)

label_dir = Path("datasets/labels")
if label_dir.exists():
    label_files = list(label_dir.glob("*.txt"))
    class_ids = []
    
    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_ids.append(cls_id)
        except:
            continue
    
    class_counter = Counter(class_ids)
    
    print(f"标签文件总数: {len(label_files)}")
    print(f"总目标数: {len(class_ids)}")
    print(f"实际使用的类别: {sorted(class_counter.keys())}")
    print(f"类别数量: {len(class_counter)}")
    
    print(f"\n类别分布:")
    for cls_id in sorted(class_counter.keys()):
        count = class_counter[cls_id]
        percentage = count / len(class_ids) * 100
        print(f"  class_id {cls_id}: {count:6d} ({percentage:5.2f}%)")
else:
    print(f"❌ 标签目录不存在: {label_dir}")

# 3. 查找JSON文件
print("\n\n📄 3. 查找JSON文件并检查类别:")
print("-"*80)

# 常见JSON位置
json_paths = [
    "datasets/annotations.json",
    "datasets/instances.json",
    "datasets/train.json",
    "F:/PPE1/calibration_dataset/annotations.json",
    "F:/PPE1/calibration_dataset/instances.json",
]

found_json = False
for json_path in json_paths:
    if Path(json_path).exists():
        found_json = True
        print(f"✅ 找到JSON文件: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"  JSON中的类别数: {len(categories)}")
                print(f"  类别列表:")
                for cat in categories:
                    cat_id = cat.get('id', '?')
                    cat_name = cat.get('name', 'unknown')
                    print(f"    {cat_id}: {cat_name}")
            else:
                print(f"  ⚠️  JSON文件中没有'categories'字段")
        except Exception as e:
            print(f"  ❌ 读取失败: {e}")
        break

if not found_json:
    print("⚠️  在常见位置未找到JSON文件")
    print("   请手动提供JSON文件路径")

# 4. 检查数据集路径
print("\n\n📂 4. 检查数据集路径配置:")
print("-"*80)

try:
    # 读取train_clean.txt前几行
    with open("datasets/train_clean.txt", 'r') as f:
        train_paths = [line.strip() for line in f.readlines()[:5]]
    
    print(f"train_clean.txt 前5行:")
    for path in train_paths:
        exists = "✅" if Path(path).exists() else "❌"
        print(f"  {exists} {path}")
    
    # 检查是否指向F盘
    if train_paths and 'F:' in train_paths[0]:
        print(f"\n⚠️  注意: 数据集路径指向F盘!")
        print(f"   当前路径: F:/PPE1/calibration_dataset/")
        print(f"   本地路径: C:/Users/Administrator/Desktop/ultralytics-main/datasets/")
except Exception as e:
    print(f"❌ 无法读取train_clean.txt: {e}")

# 5. 总结分析
print("\n\n" + "="*80)
print("📋 问题分析")
print("="*80)

print(f"""
可能的原因：

1. **标签转换脚本设置了nc=14**
   - 原始JSON可能有8个类别
   - 但转换脚本可能：
     * 预留了更多类别位置
     * 使用了错误的类别映射
     * 包含了未使用的类别ID

2. **数据集配置复制自其他项目**
   - safe.yaml可能复制自有14个类别的项目
   - 但实际数据只有2个类别在使用

3. **类别ID不连续**
   - JSON中可能定义了8个类别
   - 但类别ID可能是: [0,1,2,3,5,6,7,8,10,13] 等不连续的ID
   - 最大ID是13，所以nc需要设为14

建议：
1. 检查原始JSON文件确认实际有多少类别
2. 检查标签转换脚本（如XML2TXT.py）
3. 如果只用2个类别（person, helmet），直接改nc=2
4. 如果需要8个类别，需要重新转换标签
""")

print("="*80)

