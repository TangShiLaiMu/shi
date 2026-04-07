#!/usr/bin/env python3
"""
检查 tasks.py 当前的内容
"""

file_path = 'ultralytics/nn/tasks.py'

print("🔍 检查 tasks.py 第1054-1070行...")
print("=" * 80)

with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 显示第1054-1070行
start = 1053  # 0-indexed
end = 1070

for i in range(start, min(end, len(lines))):
    print(f"{i+1:4d}| {lines[i]}", end='')

print("\n" + "=" * 80)

# 检查是否包含 tuple 处理
has_tuple_handling = any('isinstance(x, tuple)' in line for line in lines[start:end])

if has_tuple_handling:
    print("✅ 已包含 tuple 处理逻辑")
else:
    print("❌ 缺少 tuple 处理逻辑")
    print("\n需要添加：")
    print("   if isinstance(x, tuple):")
    print("       x_outputs = x[1] if len(x) > 1 else x[0]")
    print("       if isinstance(x_outputs, list):")
    print("           detection_outputs.extend(x_outputs)")



