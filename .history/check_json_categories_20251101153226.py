#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查F盘JSON文件中的类别定义
"""

import json
from pathlib import Path
from collections import Counter

print("="*80)
print("🔍 检查JSON文件中的类别定义")
print("="*80)

# 检查F盘JSON文件
json_dir = Path("F:/PPE1/calibration_dataset/train/labels")

print(f"\n📂 JSON目录: {json_dir}")
print("-"*80)

if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    print(f"\n请提供正确的JSON文件路径")
else:
    # 查找JSON文件
    json_files = list(json_dir.glob("*.json"))
    
    if not json_files:
        print(f"❌ 在 {json_dir} 中没有找到.json文件")
        print(f"\n目录中的文件:")
        all_files = list(json_dir.glob("*"))[:10]
        for f in all_files:
            print(f"  {f.name}")
    else:
        print(f"✅ 找到 {len(json_files)} 个JSON文件")
        
        # 检查第一个JSON文件
        sample_json = json_files[0]
        print(f"\n📄 示例JSON文件: {sample_json.name}")
        print("-"*80)
        
        try:
            with open(sample_json, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            print(f"JSON结构:")
            print(f"  顶层键: {list(json_data.keys())}")
            
            # 检查categories
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"\n✅ 找到categories字段，包含 {len(categories)} 个类别:")
                for i, cat in enumerate(categories, 1):
                    cat_id = cat.get('id', '?')
                    cat_name = cat.get('name', 'unknown')
                    supercategory = cat.get('supercategory', 'N/A')
                    print(f"  {i}. ID={cat_id}, name='{cat_name}', supercategory='{supercategory}'")
                
                # 分析最大ID
                cat_ids = [cat.get('id', 0) for cat in categories]
                max_cat_id = max(cat_ids) if cat_ids else 0
                print(f"\n📊 类别ID范围: 0 ~ {max_cat_id}")
                print(f"   实际类别数: {len(categories)}")
                print(f"   应设置nc: {max_cat_id + 1}")
                
            elif 'annotations' in json_data:
                # 从annotations中提取类别
                annotations = json_data['annotations']
                print(f"\n✅ 找到annotations字段，包含 {len(annotations)} 个标注")
                
                # 统计类别
                category_ids = [ann.get('category_id', 0) for ann in annotations[:1000]]
                cat_counter = Counter(category_ids)
                
                print(f"\n使用的类别ID (前1000个标注):")
                for cat_id in sorted(cat_counter.keys()):
                    count = cat_counter[cat_id]
                    print(f"  category_id {cat_id}: {count} 个标注")
                
                max_cat_id = max(category_ids) if category_ids else 0
                print(f"\n📊 最大category_id: {max_cat_id}")
                print(f"   应设置nc: {max_cat_id + 1}")
            else:
                print(f"\n⚠️  JSON中没有'categories'或'annotations'字段")
                print(f"   JSON内容片段:")
                import json as js
                print(js.dumps(json_data, indent=2, ensure_ascii=False)[:500])
                
        except Exception as e:
            print(f"❌ 读取JSON文件失败: {e}")
            import traceback
            traceback.print_exc()

# 检查是否有全局的JSON文件
print("\n\n" + "="*80)
print("🔍 检查全局JSON配置文件")
print("="*80)

global_json_paths = [
    "F:/PPE1/calibration_dataset/annotations.json",
    "F:/PPE1/calibration_dataset/instances.json",
    "F:/PPE1/calibration_dataset/train.json",
    "F:/PPE1/calibration_dataset/train/annotations.json",
]

for json_path in global_json_paths:
    if Path(json_path).exists():
        print(f"\n✅ 找到: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"  类别数: {len(categories)}")
                for cat in categories:
                    print(f"    {cat.get('id')}: {cat.get('name')}")
        except:
            pass

# 总结
print("\n\n" + "="*80)
print("📋 问题根源分析")
print("="*80)

print("""
根据检查结果：

情况1: JSON中实际有8个类别
  → 但nc=14是因为类别ID不连续
  → 例如：[0,1,2,3,5,6,7,13]，最大ID=13，所以nc=14

情况2: 标签转换脚本错误
  → JSON有8个类别，但转换时只转了2个
  → 需要重新转换标签

情况3: 数据集分多批次
  → 不同批次使用不同的类别ID
  → 总共定义了14个类别位置，但只用了部分

建议：
1. 查看上面的JSON分析结果
2. 确认实际需要多少个类别
3. 决定：
   - 如果只用2类 → nc=2
   - 如果用8类但ID连续 → nc=8
   - 如果用8类但ID=0~13 → nc=14（保留当前）
""")

print("="*80)


# -*- coding: utf-8 -*-
"""
检查F盘JSON文件中的类别定义
"""

import json
from pathlib import Path
from collections import Counter

print("="*80)
print("🔍 检查JSON文件中的类别定义")
print("="*80)

# 检查F盘JSON文件
json_dir = Path("F:/PPE1/calibration_dataset/train/labels")

print(f"\n📂 JSON目录: {json_dir}")
print("-"*80)

if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    print(f"\n请提供正确的JSON文件路径")
else:
    # 查找JSON文件
    json_files = list(json_dir.glob("*.json"))
    
    if not json_files:
        print(f"❌ 在 {json_dir} 中没有找到.json文件")
        print(f"\n目录中的文件:")
        all_files = list(json_dir.glob("*"))[:10]
        for f in all_files:
            print(f"  {f.name}")
    else:
        print(f"✅ 找到 {len(json_files)} 个JSON文件")
        
        # 检查第一个JSON文件
        sample_json = json_files[0]
        print(f"\n📄 示例JSON文件: {sample_json.name}")
        print("-"*80)
        
        try:
            with open(sample_json, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            print(f"JSON结构:")
            print(f"  顶层键: {list(json_data.keys())}")
            
            # 检查categories
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"\n✅ 找到categories字段，包含 {len(categories)} 个类别:")
                for i, cat in enumerate(categories, 1):
                    cat_id = cat.get('id', '?')
                    cat_name = cat.get('name', 'unknown')
                    supercategory = cat.get('supercategory', 'N/A')
                    print(f"  {i}. ID={cat_id}, name='{cat_name}', supercategory='{supercategory}'")
                
                # 分析最大ID
                cat_ids = [cat.get('id', 0) for cat in categories]
                max_cat_id = max(cat_ids) if cat_ids else 0
                print(f"\n📊 类别ID范围: 0 ~ {max_cat_id}")
                print(f"   实际类别数: {len(categories)}")
                print(f"   应设置nc: {max_cat_id + 1}")
                
            elif 'annotations' in json_data:
                # 从annotations中提取类别
                annotations = json_data['annotations']
                print(f"\n✅ 找到annotations字段，包含 {len(annotations)} 个标注")
                
                # 统计类别
                category_ids = [ann.get('category_id', 0) for ann in annotations[:1000]]
                cat_counter = Counter(category_ids)
                
                print(f"\n使用的类别ID (前1000个标注):")
                for cat_id in sorted(cat_counter.keys()):
                    count = cat_counter[cat_id]
                    print(f"  category_id {cat_id}: {count} 个标注")
                
                max_cat_id = max(category_ids) if category_ids else 0
                print(f"\n📊 最大category_id: {max_cat_id}")
                print(f"   应设置nc: {max_cat_id + 1}")
            else:
                print(f"\n⚠️  JSON中没有'categories'或'annotations'字段")
                print(f"   JSON内容片段:")
                import json as js
                print(js.dumps(json_data, indent=2, ensure_ascii=False)[:500])
                
        except Exception as e:
            print(f"❌ 读取JSON文件失败: {e}")
            import traceback
            traceback.print_exc()

# 检查是否有全局的JSON文件
print("\n\n" + "="*80)
print("🔍 检查全局JSON配置文件")
print("="*80)

global_json_paths = [
    "F:/PPE1/calibration_dataset/annotations.json",
    "F:/PPE1/calibration_dataset/instances.json",
    "F:/PPE1/calibration_dataset/train.json",
    "F:/PPE1/calibration_dataset/train/annotations.json",
]

for json_path in global_json_paths:
    if Path(json_path).exists():
        print(f"\n✅ 找到: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"  类别数: {len(categories)}")
                for cat in categories:
                    print(f"    {cat.get('id')}: {cat.get('name')}")
        except:
            pass

# 总结
print("\n\n" + "="*80)
print("📋 问题根源分析")
print("="*80)

print("""
根据检查结果：

情况1: JSON中实际有8个类别
  → 但nc=14是因为类别ID不连续
  → 例如：[0,1,2,3,5,6,7,13]，最大ID=13，所以nc=14

情况2: 标签转换脚本错误
  → JSON有8个类别，但转换时只转了2个
  → 需要重新转换标签

情况3: 数据集分多批次
  → 不同批次使用不同的类别ID
  → 总共定义了14个类别位置，但只用了部分

建议：
1. 查看上面的JSON分析结果
2. 确认实际需要多少个类别
3. 决定：
   - 如果只用2类 → nc=2
   - 如果用8类但ID连续 → nc=8
   - 如果用8类但ID=0~13 → nc=14（保留当前）
""")

print("="*80)

