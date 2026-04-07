#!/usr/bin/env python3
"""
找出我们在loss.py和tal.py中具体做的修改
输出需要回滚的代码行
"""

import re
from pathlib import Path

print("=" * 80)
print("🔍 查找我们的修改标记")
print("=" * 80)

files_to_check = [
    'ultralytics/utils/loss.py',
    'ultralytics/utils/tal.py',
]

# 我们的修改通常有这些标记
our_markers = [
    r'🔧',
    r'✅',
    r'修复',
    r'双检测头',
    r'FTInfer',
    r'激进',
    r'EdgeAware',
    r'gt_\(-?\d+',  # gt_(-32.0) 等
]

for file_path in files_to_check:
    print(f"\n{'='*80}")
    print(f"📄 检查: {file_path}")
    print(f"{'='*80}\n")
    
    file = Path(file_path)
    if not file.exists():
        print(f"⚠️  文件不存在: {file}")
        continue
    
    with open(file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modifications = []
    
    for i, line in enumerate(lines, 1):
        for marker in our_markers:
            if re.search(marker, line):
                modifications.append((i, line.strip()))
                break
    
    if modifications:
        print(f"发现 {len(modifications)} 处修改:\n")
        for line_num, line_content in modifications[:20]:  # 显示前20个
            print(f"  L{line_num}: {line_content[:100]}")
        
        if len(modifications) > 20:
            print(f"\n  ... 还有 {len(modifications) - 20} 处修改")
    else:
        print("✅ 未发现明显的修改标记")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)
print("\n由于版本差异太大，建议:")
print("  1. 使用纯净YOLOv8-main目录训练")
print("  2. 或者下载官方v8.2.88版本，只保留EdgeAware相关修改")
print("=" * 80)


"""
找出我们在loss.py和tal.py中具体做的修改
输出需要回滚的代码行
"""

import re
from pathlib import Path

print("=" * 80)
print("🔍 查找我们的修改标记")
print("=" * 80)

files_to_check = [
    'ultralytics/utils/loss.py',
    'ultralytics/utils/tal.py',
]

# 我们的修改通常有这些标记
our_markers = [
    r'🔧',
    r'✅',
    r'修复',
    r'双检测头',
    r'FTInfer',
    r'激进',
    r'EdgeAware',
    r'gt_\(-?\d+',  # gt_(-32.0) 等
]

for file_path in files_to_check:
    print(f"\n{'='*80}")
    print(f"📄 检查: {file_path}")
    print(f"{'='*80}\n")
    
    file = Path(file_path)
    if not file.exists():
        print(f"⚠️  文件不存在: {file}")
        continue
    
    with open(file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modifications = []
    
    for i, line in enumerate(lines, 1):
        for marker in our_markers:
            if re.search(marker, line):
                modifications.append((i, line.strip()))
                break
    
    if modifications:
        print(f"发现 {len(modifications)} 处修改:\n")
        for line_num, line_content in modifications[:20]:  # 显示前20个
            print(f"  L{line_num}: {line_content[:100]}")
        
        if len(modifications) > 20:
            print(f"\n  ... 还有 {len(modifications) - 20} 处修改")
    else:
        print("✅ 未发现明显的修改标记")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)
print("\n由于版本差异太大，建议:")
print("  1. 使用纯净YOLOv8-main目录训练")
print("  2. 或者下载官方v8.2.88版本，只保留EdgeAware相关修改")
print("=" * 80)

