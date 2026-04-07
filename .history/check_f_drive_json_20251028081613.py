#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查F盘JSON文件中的类别
"""

import json
from pathlib import Path
from collections import Counter

print("="*80)
print("🔍 检查F盘JSON文件")
print("="*80)

# 检查F盘labels目录
json_dir = Path("F:/PPE1/calibration_dataset/train/labels")
print(f"\n📂 目标目录: {json_dir}")

if not json_dir.exists():
    print(f"❌ 目录不存在: {json_dir}")
    print(f"\n替代检查位置:")
    alt_paths = [
        "F:/PPE1/calibration_dataset/train",
        "F:/PPE1/calibration_dataset",
        "F:/PPE1/calibration_dataset/annotations",
    ]
    for alt_path in alt_paths:
        alt_dir = Path(alt_path)
        if alt_dir.exists():
            json_files = list(alt_dir.glob("*.json"))
            if json_files:
                print(f"  ✅ {alt_path}: {len(json_files)} 个JSON文件")
                for jf in json_files[:5]:
                    print(f"     - {jf.name}")
            else:
                print(f"  📁 {alt_path}: 存在但无JSON文件")
        else:
            print(f"  ❌ {alt_path}: 不存在")
else:
    print(f"✅ 目录存在")
    
    # 查找JSON文件
    json_files = list(json_dir.glob("*.json"))
    print(f"  找到 {len(json_files)} 个JSON文件")
    
    if json_files:
        # 检查第一个JSON文件
        json_file = json_files[0]
        print(f"\n📄 检查文件: {json_file.name}")
        print("-"*80)
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            print(f"JSON结构:")
            for key in json_data.keys():
                if isinstance(json_data[key], list):
                    print(f"  - {key}: {len(json_data[key])} 项")
                else:
                    print(f"  - {key}: {type(json_data[key]).__name__}")
            
            # 检查categories
            if 'categories' in json_data:
                categories = json_data['categories']
                print(f"\n✅ 找到 {len(categories)} 个类别:")
                print("-"*80)
                for cat in categories:
                    cat_id = cat.get('id', '?')
                    cat_name = cat.get('name', 'unknown')
                    print(f"  ID {cat_id}: {cat_name}")
                
                # 统计annotations中实际使用的类别
                if 'annotations' in json_data:
                    annotations = json_data['annotations']
                    category_ids = [ann['category_id'] for ann in annotations if 'category_id' in ann]
                    category_counter = Counter(category_ids)
                    
                    print(f"\n📊 Annotations中实际使用的类别:")
                    print("-"*80)
                    print(f"  总标注数: {len(annotations)}")
                    print(f"  使用的类别: {sorted(category_counter.keys())}")
                    
                    for cat_id in sorted(category_counter.keys()):
                        count = category_counter[cat_id]
                        # 找到对应的类别名
                        cat_name = next((c['name'] for c in categories if c['id'] == cat_id), 'unknown')
                        percentage = count / len(annotations) * 100
                        print(f"  ID {cat_id} ({cat_name}): {count:6d} ({percentage:5.2f}%)")
            
            else:
                print(f"\n⚠️  JSON文件中没有'categories'字段")
                print(f"   可能不是COCO格式的JSON")
                
        except Exception as e:
            print(f"❌ 读取失败: {e}")
            import traceback
            traceback.print_exc()
    
    else:
        # 如果没有JSON，检查是否有_annotations.coco.json这样的文件
        print(f"\n⚠️  没有找到.json文件")
        print(f"   检查其他可能的文件...")
        
        all_files = list(json_dir.glob("*"))[:20]
        if all_files:
            print(f"  目录中的文件（前20个）:")
            for f in all_files:
                print(f"    - {f.name}")

# 总结
print("\n\n" + "="*80)
print("💡 分析与建议")
print("="*80)

print("""
根据检查结果：

情况1: 如果JSON中有8个类别
→ 需要重新转换标签，确保所有8个类别都被正确转换

情况2: 如果JSON中只有2个类别（person, helmet）
→ safe.yaml的nc=14是错误的，应该改为nc=2

情况3: 如果JSON中有14个类别但只使用了2个
→ 可以改nc=2，或保持nc=14但训练会慢

下一步：
1. 根据上面的输出确认JSON中实际有多少类别
2. 决定是否需要重新转换标签
3. 修改safe.yaml的nc配置
""")

print("="*80)

