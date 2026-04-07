#!/usr/bin/env python3
"""修复 Filter.py 的重复代码块"""

from pathlib import Path

print("=" * 80)
print("🔧 修复 Filter.py 重复代码")
print("=" * 80)

filter_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py')

if not filter_file.exists():
    print(f"\n❌ 文件不存在: {filter_file}")
    exit(1)

print(f"\n📂 读取文件: {filter_file}")

# 读取文件
with open(filter_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"   总行数: {len(lines)}")

# 显示问题区域
print(f"\n🔍 问题代码 (L160-174):")
print("=" * 80)
for i in range(159, min(174, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    indent = len(line_content) - len(line_content.lstrip())
    marker = "❌" if 167 <= line_num <= 173 else "✅"
    print(f"{marker} L{line_num:3d} [{indent:2d}] {line_content}")
print("=" * 80)

# 备份
backup_file = filter_file.with_suffix('.py.backup')
print(f"\n📦 备份到: {backup_file}")
with open(backup_file, 'w', encoding='utf-8') as f:
    f.writelines(lines)

# 删除重复的L167-173（索引166-172，共7行）
print(f"\n🗑️  删除重复代码 (L167-173)...")
if len(lines) >= 173:
    # 删除索引166-172的7行
    del lines[166:173]
    print(f"   ✅ 已删除7行重复代码")
else:
    print(f"   ⚠️  文件行数不足")

# 写入修复后的文件
print(f"\n💾 保存修复后的文件...")
with open(filter_file, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f"   ✅ 已保存")

# 显示修复后的内容
print(f"\n🔍 修复后的代码 (L160-167):")
print("=" * 80)
for i in range(159, min(167, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    indent = len(line_content) - len(line_content.lstrip())
    print(f"✅ L{line_num:3d} [{indent:2d}] {line_content}")
print("=" * 80)

print("\n" + "=" * 80)
print("✅ 修复完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py")

print("\n" + "=" * 80)

"""修复 Filter.py 的重复代码块"""

from pathlib import Path

print("=" * 80)
print("🔧 修复 Filter.py 重复代码")
print("=" * 80)

filter_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py')

if not filter_file.exists():
    print(f"\n❌ 文件不存在: {filter_file}")
    exit(1)

print(f"\n📂 读取文件: {filter_file}")

# 读取文件
with open(filter_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"   总行数: {len(lines)}")

# 显示问题区域
print(f"\n🔍 问题代码 (L160-174):")
print("=" * 80)
for i in range(159, min(174, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    indent = len(line_content) - len(line_content.lstrip())
    marker = "❌" if 167 <= line_num <= 173 else "✅"
    print(f"{marker} L{line_num:3d} [{indent:2d}] {line_content}")
print("=" * 80)

# 备份
backup_file = filter_file.with_suffix('.py.backup')
print(f"\n📦 备份到: {backup_file}")
with open(backup_file, 'w', encoding='utf-8') as f:
    f.writelines(lines)

# 删除重复的L167-173（索引166-172，共7行）
print(f"\n🗑️  删除重复代码 (L167-173)...")
if len(lines) >= 173:
    # 删除索引166-172的7行
    del lines[166:173]
    print(f"   ✅ 已删除7行重复代码")
else:
    print(f"   ⚠️  文件行数不足")

# 写入修复后的文件
print(f"\n💾 保存修复后的文件...")
with open(filter_file, 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f"   ✅ 已保存")

# 显示修复后的内容
print(f"\n🔍 修复后的代码 (L160-167):")
print("=" * 80)
for i in range(159, min(167, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    indent = len(line_content) - len(line_content.lstrip())
    print(f"✅ L{line_num:3d} [{indent:2d}] {line_content}")
print("=" * 80)

print("\n" + "=" * 80)
print("✅ 修复完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py")

print("\n" + "=" * 80)

