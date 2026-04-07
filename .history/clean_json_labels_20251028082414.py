#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理JSON中的异常label：
1. 'NO-hardhat' (4个) → 统一为 'NO-Hardhat'
2. 'd' (1个) → 删除
3. 'Glove' (1个) → 修正为 'Gloves'
"""

import json
from pathlib import Path
import shutil

print("="*80)
print("🧹 清理JSON标签")
print("="*80)

json_dir = Path("F:/PPE1/calibration_dataset/train/labels")
backup_dir = json_dir.parent / "labels_backup"

# 创建备份
if not backup_dir.exists():
    print(f"\n📦 创建备份目录: {backup_dir}")
    backup_dir.mkdir(parents=True, exist_ok=True)

# 统计
files_to_fix = []
fixed_count = {
    'NO-hardhat→NO-Hardhat': 0,
    'd→deleted': 0,
    'Glove→Gloves': 0
}

# 扫描需要修复的文件
print(f"\n🔍 扫描需要修复的文件...")
json_files = list(json_dir.glob("*.json"))

for json_file in json_files:
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        needs_fix = False
        if 'shapes' in data:
            for shape in data['shapes']:
                label = shape.get('label', '')
                if label in ['NO-hardhat', 'd', 'Glove']:
                    needs_fix = True
                    files_to_fix.append(json_file)
                    break
    except:
        continue

print(f"✅ 找到 {len(files_to_fix)} 个需要修复的文件")

if len(files_to_fix) == 0:
    print("✅ 没有需要修复的文件")
    exit(0)

# 确认修复
print(f"\n⚠️  将要修复 {len(files_to_fix)} 个文件:")
print(f"  - 'NO-hardhat' → 'NO-Hardhat'")
print(f"  - 'd' → 删除")
print(f"  - 'Glove' → 'Gloves'")
print(f"\n备份将保存到: {backup_dir}")

input("\n按Enter键继续，或Ctrl+C取消...")

# 修复文件
print(f"\n🔧 开始修复...")
for json_file in files_to_fix:
    try:
        # 读取
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 备份
        backup_file = backup_dir / json_file.name
        if not backup_file.exists():
            shutil.copy2(json_file, backup_file)
        
        # 修复
        modified = False
        if 'shapes' in data:
            shapes_to_keep = []
            for shape in data['shapes']:
                label = shape.get('label', '')
                
                if label == 'NO-hardhat':
                    shape['label'] = 'NO-Hardhat'
                    fixed_count['NO-hardhat→NO-Hardhat'] += 1
                    modified = True
                    shapes_to_keep.append(shape)
                
                elif label == 'd':
                    # 删除这个shape
                    fixed_count['d→deleted'] += 1
                    modified = True
                    # 不添加到shapes_to_keep
                
                elif label == 'Glove':
                    shape['label'] = 'Gloves'
                    fixed_count['Glove→Gloves'] += 1
                    modified = True
                    shapes_to_keep.append(shape)
                
                else:
                    shapes_to_keep.append(shape)
            
            data['shapes'] = shapes_to_keep
        
        # 保存
        if modified:
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    
    except Exception as e:
        print(f"❌ 修复失败 {json_file.name}: {e}")
        continue

# 报告
print(f"\n✅ 修复完成!")
print("-"*80)
for fix_type, count in fixed_count.items():
    if count > 0:
        print(f"  {fix_type}: {count} 处")

print(f"\n📊 现在JSON中应该只有以下label:")
final_labels = [
    'Hardhat',
    'NO-Hardhat',
    'Safety Vest',
    'NO-Safety Vest',
    'Gloves',
    'NO-Gloves',
    'Goggles',
    'NO-Goggles'
]
print(f"  共 {len(final_labels)} 个label:")
for i, label in enumerate(final_labels, 1):
    print(f"    {i}. '{label}'")

print(f"\n💡 下一步:")
print(f"  1. 运行验证脚本确认修复成功")
print(f"  2. 重新生成.txt标签文件（如果需要包含这8个类别）")
print(f"  3. 或者保持当前nc=2（只用person和helmet）")

print("="*80)

