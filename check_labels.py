#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查标签文件内容
"""

from pathlib import Path

label_dir = Path("datasets/labels")
label_files = sorted(list(label_dir.glob("*.txt")))[:10]

print("="*80)
print("📂 检查标签文件内容")
print("="*80)

for i, label_file in enumerate(label_files):
    print(f"\n文件 {i+1}: {label_file.name}")
    print("-"*80)
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()[:3]  # 只显示前3行
            if lines:
                for j, line in enumerate(lines, 1):
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = parts[0]
                        x, y, w, h = parts[1:5]
                        print(f"  行{j}: class={cls_id}, x={x}, y={y}, w={w}, h={h}")
                    else:
                        print(f"  行{j}: {line.strip()}")
            else:
                print("  (空文件)")
    except Exception as e:
        print(f"  错误: {e}")

print("\n" + "="*80)

