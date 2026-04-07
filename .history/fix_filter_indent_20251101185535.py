#!/usr/bin/env python3
"""修复 Filter.py 的缩进错误"""

from pathlib import Path

print("=" * 80)
print("🔧 修复 Filter.py 缩进错误")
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

# 显示错误行附近的内容
print(f"\n🔍 检查第167行附近 (160-175):")
print("=" * 80)
for i in range(159, min(176, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    # 显示缩进级别
    indent_level = len(line_content) - len(line_content.lstrip())
    marker = "❌" if line_num == 167 else "  "
    print(f"{marker} L{line_num:3d} [缩进:{indent_level:2d}] {repr(line_content)}")

print("=" * 80)

# 尝试自动修复常见的缩进错误
print(f"\n🔧 尝试自动修复...")

fixed = False
for i in range(len(lines)):
    line = lines[i]
    # 检查是否有混合的tab和空格
    if '\t' in line:
        lines[i] = line.replace('\t', '    ')
        fixed = True
        print(f"   L{i+1}: 已将tab转换为空格")

# 特别处理第167行
if len(lines) >= 167:
    line_167 = lines[166]
    # 如果是 bias_init 方法内部，应该缩进8或12空格
    # 检查上一行
    if len(lines) >= 166:
        prev_line = lines[165].strip()
        print(f"\n   L166: {repr(prev_line)}")
        print(f"   L167: {repr(line_167.rstrip())}")
        
        # 如果L167是方法内的语句，检查合理的缩进
        if 'b[:2].fill_' in line_167:
            # 这应该是在方法内部，检查前面的缩进
            # 通常应该是8或12空格
            current_indent = len(line_167) - len(line_167.lstrip())
            print(f"   当前缩进: {current_indent} 空格")
            
            # 如果缩进不合理，尝试修复
            if current_indent < 8 or current_indent > 16:
                print(f"   ⚠️  缩进异常，尝试修复为12空格")
                lines[166] = ' ' * 12 + line_167.lstrip()
                fixed = True

if fixed:
    # 备份原文件
    backup_file = filter_file.with_suffix('.py.backup')
    print(f"\n📦 备份原文件: {backup_file}")
    with open(backup_file, 'w', encoding='utf-8') as f:
        # 读取原始内容
        with open(filter_file, 'r', encoding='utf-8') as orig:
            f.write(orig.read())
    
    # 写入修复后的文件
    print(f"\n💾 写入修复后的文件...")
    with open(filter_file, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print(f"   ✅ 已修复并保存")
    
    # 显示修复后的内容
    print(f"\n🔍 修复后的第167行附近:")
    print("=" * 80)
    for i in range(159, min(176, len(lines))):
        line_num = i + 1
        line_content = lines[i].rstrip('\n')
        indent_level = len(line_content) - len(line_content.lstrip())
        marker = "✅" if line_num == 167 else "  "
        print(f"{marker} L{line_num:3d} [缩进:{indent_level:2d}] {line_content}")
    print("=" * 80)
else:
    print(f"\n   ℹ️  未检测到明显的缩进错误")
    print(f"   可能需要手动检查")

print("\n" + "=" * 80)
print("📋 下一步:")
print("   python test_import.py  # 重新测试")
print("\n如果仍有错误:")
print("   nano /root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py +167")
print("=" * 80)

"""修复 Filter.py 的缩进错误"""

from pathlib import Path

print("=" * 80)
print("🔧 修复 Filter.py 缩进错误")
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

# 显示错误行附近的内容
print(f"\n🔍 检查第167行附近 (160-175):")
print("=" * 80)
for i in range(159, min(176, len(lines))):
    line_num = i + 1
    line_content = lines[i].rstrip('\n')
    # 显示缩进级别
    indent_level = len(line_content) - len(line_content.lstrip())
    marker = "❌" if line_num == 167 else "  "
    print(f"{marker} L{line_num:3d} [缩进:{indent_level:2d}] {repr(line_content)}")

print("=" * 80)

# 尝试自动修复常见的缩进错误
print(f"\n🔧 尝试自动修复...")

fixed = False
for i in range(len(lines)):
    line = lines[i]
    # 检查是否有混合的tab和空格
    if '\t' in line:
        lines[i] = line.replace('\t', '    ')
        fixed = True
        print(f"   L{i+1}: 已将tab转换为空格")

# 特别处理第167行
if len(lines) >= 167:
    line_167 = lines[166]
    # 如果是 bias_init 方法内部，应该缩进8或12空格
    # 检查上一行
    if len(lines) >= 166:
        prev_line = lines[165].strip()
        print(f"\n   L166: {repr(prev_line)}")
        print(f"   L167: {repr(line_167.rstrip())}")
        
        # 如果L167是方法内的语句，检查合理的缩进
        if 'b[:2].fill_' in line_167:
            # 这应该是在方法内部，检查前面的缩进
            # 通常应该是8或12空格
            current_indent = len(line_167) - len(line_167.lstrip())
            print(f"   当前缩进: {current_indent} 空格")
            
            # 如果缩进不合理，尝试修复
            if current_indent < 8 or current_indent > 16:
                print(f"   ⚠️  缩进异常，尝试修复为12空格")
                lines[166] = ' ' * 12 + line_167.lstrip()
                fixed = True

if fixed:
    # 备份原文件
    backup_file = filter_file.with_suffix('.py.backup')
    print(f"\n📦 备份原文件: {backup_file}")
    with open(backup_file, 'w', encoding='utf-8') as f:
        # 读取原始内容
        with open(filter_file, 'r', encoding='utf-8') as orig:
            f.write(orig.read())
    
    # 写入修复后的文件
    print(f"\n💾 写入修复后的文件...")
    with open(filter_file, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print(f"   ✅ 已修复并保存")
    
    # 显示修复后的内容
    print(f"\n🔍 修复后的第167行附近:")
    print("=" * 80)
    for i in range(159, min(176, len(lines))):
        line_num = i + 1
        line_content = lines[i].rstrip('\n')
        indent_level = len(line_content) - len(line_content.lstrip())
        marker = "✅" if line_num == 167 else "  "
        print(f"{marker} L{line_num:3d} [缩进:{indent_level:2d}] {line_content}")
    print("=" * 80)
else:
    print(f"\n   ℹ️  未检测到明显的缩进错误")
    print(f"   可能需要手动检查")

print("\n" + "=" * 80)
print("📋 下一步:")
print("   python test_import.py  # 重新测试")
print("\n如果仍有错误:")
print("   nano /root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py +167")
print("=" * 80)

