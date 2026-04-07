#!/usr/bin/env python3
"""替换核心文件，解决版本冲突"""

import shutil
from pathlib import Path

print("=" * 80)
print("🔧 替换核心文件（保留 EdgeAware 自定义）")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    exit(1)

# 需要替换的文件（不包括 EdgeAware 自定义文件）
files_to_replace = [
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/modules/block.py',
    'ultralytics/nn/modules/conv.py',
    'ultralytics/nn/modules/transformer.py',
    'ultralytics/nn/modules/utils.py',
]

print(f"\n📋 将替换 {len(files_to_replace)} 个文件...")

success_count = 0
failed_count = 0

for file_path in files_to_replace:
    source = official_dir / file_path
    target = main_dir / file_path
    backup = main_dir / f"{file_path}.backup"
    
    if not source.exists():
        print(f"  ⚠️  跳过（官方文件不存在）: {file_path}")
        failed_count += 1
        continue
    
    # 备份
    if target.exists() and not backup.exists():
        shutil.copy2(target, backup)
    
    # 替换
    try:
        shutil.copy2(source, target)
        print(f"  ✅ {file_path}")
        success_count += 1
    except Exception as e:
        print(f"  ❌ {file_path}: {e}")
        failed_count += 1

print("\n" + "=" * 80)
print(f"✅ 完成：{success_count} 个成功，{failed_count} 个失败")
print("=" * 80)

print("\n📋 保留的 EdgeAware 文件:")
edgeaware_files = [
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/network/',
    'ultralytics/nn/modules/fourier_fitting.py',
]
for f in edgeaware_files:
    path = main_dir / f
    status = "✅" if path.exists() else "❌"
    print(f"  {status} {f}")

print("\n📝 下一步:")
print("   python test_import.py  # 测试导入")

print("\n" + "=" * 80)

"""替换核心文件，解决版本冲突"""

import shutil
from pathlib import Path

print("=" * 80)
print("🔧 替换核心文件（保留 EdgeAware 自定义）")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    exit(1)

# 需要替换的文件（不包括 EdgeAware 自定义文件）
files_to_replace = [
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/modules/block.py',
    'ultralytics/nn/modules/conv.py',
    'ultralytics/nn/modules/transformer.py',
    'ultralytics/nn/modules/utils.py',
]

print(f"\n📋 将替换 {len(files_to_replace)} 个文件...")

success_count = 0
failed_count = 0

for file_path in files_to_replace:
    source = official_dir / file_path
    target = main_dir / file_path
    backup = main_dir / f"{file_path}.backup"
    
    if not source.exists():
        print(f"  ⚠️  跳过（官方文件不存在）: {file_path}")
        failed_count += 1
        continue
    
    # 备份
    if target.exists() and not backup.exists():
        shutil.copy2(target, backup)
    
    # 替换
    try:
        shutil.copy2(source, target)
        print(f"  ✅ {file_path}")
        success_count += 1
    except Exception as e:
        print(f"  ❌ {file_path}: {e}")
        failed_count += 1

print("\n" + "=" * 80)
print(f"✅ 完成：{success_count} 个成功，{failed_count} 个失败")
print("=" * 80)

print("\n📋 保留的 EdgeAware 文件:")
edgeaware_files = [
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/network/',
    'ultralytics/nn/modules/fourier_fitting.py',
]
for f in edgeaware_files:
    path = main_dir / f
    status = "✅" if path.exists() else "❌"
    print(f"  {status} {f}")

print("\n📝 下一步:")
print("   python test_import.py  # 测试导入")

print("\n" + "=" * 80)

