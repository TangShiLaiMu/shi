#!/usr/bin/env python3
"""
查找所有可能的JSON文件位置
"""

from pathlib import Path

print("=" * 80)
print("🔍 查找JSON文件")
print("=" * 80)

# 可能的JSON目录
possible_dirs = [
    Path(r'F:\PPE1\calibration_dataset\train\json'),
    Path(r'F:\PPE1\calibration_dataset\train\labels'),
    Path(r'F:\PPE1\calibration_dataset\train'),
    Path(r'F:\PPE1\train\json'),
    Path(r'F:\PPE1\train\labels'),
    Path(r'F:\PPE1\train'),
    Path(r'F:\PPE1\json'),
]

json_dirs = []

for dir_path in possible_dirs:
    if dir_path.exists():
        json_files = list(dir_path.glob('*.json'))
        if json_files:
            json_dirs.append({
                'path': dir_path,
                'count': len(json_files),
                'sample': json_files[0].name if json_files else None
            })
            print(f"\n✅ {dir_path}")
            print(f"   {len(json_files)} 个.json文件")
            print(f"   示例: {json_files[0].name}")

if not json_dirs:
    print("\n❌ 未找到任何JSON文件！")
else:
    print(f"\n" + "=" * 80)
    print(f"📋 找到{len(json_dirs)}个包含JSON的目录")
    print("=" * 80)

print("\n推荐目录（用于转换）:")
if json_dirs:
    best_dir = max(json_dirs, key=lambda x: x['count'])
    print(f"  {best_dir['path']}")
    print(f"  ({best_dir['count']} 个JSON文件)")
else:
    print("  无可用JSON文件")

print("=" * 80)

