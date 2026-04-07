#!/usr/bin/env python3
"""只替换 head.py 文件，解决 TORCH_1_10 错误"""

import shutil
from pathlib import Path

print("=" * 80)
print("🔧 替换 head.py 文件")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    print(f"   路径: {official_dir}")
    exit(1)

# 源文件和目标文件
source_file = official_dir / 'ultralytics/nn/modules/head.py'
target_file = main_dir / 'ultralytics/nn/modules/head.py'
backup_file = main_dir / 'ultralytics/nn/modules/head.py.backup'

# 检查源文件
if not source_file.exists():
    print(f"\n❌ 错误: 官方 head.py 不存在")
    print(f"   路径: {source_file}")
    exit(1)

print(f"\n✅ 找到官方版本: {source_file}")

# 备份当前文件
if target_file.exists():
    print(f"\n📦 备份当前 head.py...")
    shutil.copy2(target_file, backup_file)
    print(f"   ✅ 已备份到: {backup_file}")

# 替换文件
print(f"\n📝 替换 head.py...")
shutil.copy2(source_file, target_file)
print(f"   ✅ 已替换: {target_file}")

# 验证
print(f"\n🔍 验证文件...")
if target_file.exists():
    file_size = target_file.stat().st_size
    print(f"   ✅ 文件存在，大小: {file_size} bytes")
else:
    print(f"   ❌ 文件不存在！")

# 完成
print("\n" + "=" * 80)
print("✅ head.py 替换完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py  # 测试导入")

print("\n💡 如果仍有错误:")
print("   python replace_head_only.py  # 重新运行此脚本")
print("   mv ultralytics/nn/modules/head.py.backup ultralytics/nn/modules/head.py  # 恢复备份")

print("\n" + "=" * 80)

"""只替换 head.py 文件，解决 TORCH_1_10 错误"""

import shutil
from pathlib import Path

print("=" * 80)
print("🔧 替换 head.py 文件")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    print(f"   路径: {official_dir}")
    exit(1)

# 源文件和目标文件
source_file = official_dir / 'ultralytics/nn/modules/head.py'
target_file = main_dir / 'ultralytics/nn/modules/head.py'
backup_file = main_dir / 'ultralytics/nn/modules/head.py.backup'

# 检查源文件
if not source_file.exists():
    print(f"\n❌ 错误: 官方 head.py 不存在")
    print(f"   路径: {source_file}")
    exit(1)

print(f"\n✅ 找到官方版本: {source_file}")

# 备份当前文件
if target_file.exists():
    print(f"\n📦 备份当前 head.py...")
    shutil.copy2(target_file, backup_file)
    print(f"   ✅ 已备份到: {backup_file}")

# 替换文件
print(f"\n📝 替换 head.py...")
shutil.copy2(source_file, target_file)
print(f"   ✅ 已替换: {target_file}")

# 验证
print(f"\n🔍 验证文件...")
if target_file.exists():
    file_size = target_file.stat().st_size
    print(f"   ✅ 文件存在，大小: {file_size} bytes")
else:
    print(f"   ❌ 文件不存在！")

# 完成
print("\n" + "=" * 80)
print("✅ head.py 替换完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py  # 测试导入")

print("\n💡 如果仍有错误:")
print("   python replace_head_only.py  # 重新运行此脚本")
print("   mv ultralytics/nn/modules/head.py.backup ultralytics/nn/modules/head.py  # 恢复备份")

print("\n" + "=" * 80)

