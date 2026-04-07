#!/usr/bin/env python3
"""
对比纯净YOLOv8-main和修改后ultralytics-main的关键差异
"""

import difflib
from pathlib import Path

print("=" * 80)
print("🔍 对比纯净版本和修改版本的关键文件")
print("=" * 80)

# 关键文件列表
files_to_compare = [
    'ultralytics/utils/loss.py',
    'ultralytics/utils/tal.py',
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/tasks.py',
]

base_dir = Path('.')
pure_dir = Path('YOLOv8-main')

for file_path in files_to_compare:
    print(f"\n{'='*80}")
    print(f"📄 对比: {file_path}")
    print(f"{'='*80}\n")
    
    modified_file = base_dir / file_path
    pure_file = pure_dir / file_path
    
    if not modified_file.exists():
        print(f"⚠️  修改版文件不存在: {modified_file}")
        continue
    
    if not pure_file.exists():
        print(f"⚠️  纯净版文件不存在: {pure_file}")
        continue
    
    # 读取文件
    with open(modified_file, 'r', encoding='utf-8') as f:
        modified_lines = f.readlines()
    
    with open(pure_file, 'r', encoding='utf-8') as f:
        pure_lines = f.readlines()
    
    # 生成diff
    diff = difflib.unified_diff(
        pure_lines,
        modified_lines,
        fromfile=f'纯净版/{file_path}',
        tofile=f'修改版/{file_path}',
        lineterm=''
    )
    
    diff_lines = list(diff)
    
    if not diff_lines:
        print(f"✅ 文件完全一致")
    else:
        print(f"⚠️  发现差异 ({len([l for l in diff_lines if l.startswith('+') or l.startswith('-')])} 行)")
        
        # 显示前50行差异
        for line in diff_lines[:50]:
            print(line)
        
        if len(diff_lines) > 50:
            print(f"\n... 还有 {len(diff_lines) - 50} 行差异（已省略）")

print("\n" + "=" * 80)
print("📋 总结")
print("=" * 80)
print("\n关键问题文件：")
print("  1. ultralytics/utils/loss.py - v8DetectionLoss修改")
print("  2. ultralytics/utils/tal.py - TaskAlignedAssigner修改")
print("\n建议：")
print("  1. 用纯净版本替换这两个文件")
print("  2. 或者手动回滚具体的修改")
print("=" * 80)


"""
对比纯净YOLOv8-main和修改后ultralytics-main的关键差异
"""

import difflib
from pathlib import Path

print("=" * 80)
print("🔍 对比纯净版本和修改版本的关键文件")
print("=" * 80)

# 关键文件列表
files_to_compare = [
    'ultralytics/utils/loss.py',
    'ultralytics/utils/tal.py',
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/tasks.py',
]

base_dir = Path('.')
pure_dir = Path('YOLOv8-main')

for file_path in files_to_compare:
    print(f"\n{'='*80}")
    print(f"📄 对比: {file_path}")
    print(f"{'='*80}\n")
    
    modified_file = base_dir / file_path
    pure_file = pure_dir / file_path
    
    if not modified_file.exists():
        print(f"⚠️  修改版文件不存在: {modified_file}")
        continue
    
    if not pure_file.exists():
        print(f"⚠️  纯净版文件不存在: {pure_file}")
        continue
    
    # 读取文件
    with open(modified_file, 'r', encoding='utf-8') as f:
        modified_lines = f.readlines()
    
    with open(pure_file, 'r', encoding='utf-8') as f:
        pure_lines = f.readlines()
    
    # 生成diff
    diff = difflib.unified_diff(
        pure_lines,
        modified_lines,
        fromfile=f'纯净版/{file_path}',
        tofile=f'修改版/{file_path}',
        lineterm=''
    )
    
    diff_lines = list(diff)
    
    if not diff_lines:
        print(f"✅ 文件完全一致")
    else:
        print(f"⚠️  发现差异 ({len([l for l in diff_lines if l.startswith('+') or l.startswith('-')])} 行)")
        
        # 显示前50行差异
        for line in diff_lines[:50]:
            print(line)
        
        if len(diff_lines) > 50:
            print(f"\n... 还有 {len(diff_lines) - 50} 行差异（已省略）")

print("\n" + "=" * 80)
print("📋 总结")
print("=" * 80)
print("\n关键问题文件：")
print("  1. ultralytics/utils/loss.py - v8DetectionLoss修改")
print("  2. ultralytics/utils/tal.py - TaskAlignedAssigner修改")
print("\n建议：")
print("  1. 用纯净版本替换这两个文件")
print("  2. 或者手动回滚具体的修改")
print("=" * 80)

