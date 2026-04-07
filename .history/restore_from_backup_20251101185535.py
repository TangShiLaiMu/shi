#!/usr/bin/env python3
"""从备份恢复 model.py"""

from pathlib import Path
import shutil

print("=" * 80)
print("🔍 查找并恢复 model.py")
print("=" * 80)

base_dir = Path('/root/autodl-tmp/ultralytics-main')
target_file = base_dir / 'ultralytics/nn/modules/model.py'

# 检查当前是否存在
if target_file.exists():
    print(f"\n✅ 文件已存在: {target_file}")
    print("   无需恢复")
    exit(0)

# 查找备份
backup_locations = [
    base_dir / 'edgeaware_backup_complete/ultralytics/nn/modules/model.py',
    base_dir / 'edgeaware_backup/ultralytics/nn/modules/model.py',
    base_dir / 'backup/ultralytics/nn/modules/model.py',
]

print("\n🔍 搜索备份...")
found_backup = None
for backup_path in backup_locations:
    if backup_path.exists():
        found_backup = backup_path
        print(f"  ✅ 找到备份: {backup_path}")
        break
    else:
        print(f"  ❌ 不存在: {backup_path}")

if found_backup:
    print(f"\n📦 恢复文件...")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found_backup, target_file)
    print(f"  ✅ 已恢复: {target_file}")
else:
    print("\n❌ 未找到备份")
    print("   需要从本地上传 model.py")
    print("\n📋 上传步骤:")
    print("   1. 打开 VSCode/Cursor 远程连接")
    print("   2. 将本地 model.py 拖拽到远程路径:")
    print(f"      {target_file}")

print("\n" + "=" * 80)

"""从备份恢复 model.py"""

from pathlib import Path
import shutil

print("=" * 80)
print("🔍 查找并恢复 model.py")
print("=" * 80)

base_dir = Path('/root/autodl-tmp/ultralytics-main')
target_file = base_dir / 'ultralytics/nn/modules/model.py'

# 检查当前是否存在
if target_file.exists():
    print(f"\n✅ 文件已存在: {target_file}")
    print("   无需恢复")
    exit(0)

# 查找备份
backup_locations = [
    base_dir / 'edgeaware_backup_complete/ultralytics/nn/modules/model.py',
    base_dir / 'edgeaware_backup/ultralytics/nn/modules/model.py',
    base_dir / 'backup/ultralytics/nn/modules/model.py',
]

print("\n🔍 搜索备份...")
found_backup = None
for backup_path in backup_locations:
    if backup_path.exists():
        found_backup = backup_path
        print(f"  ✅ 找到备份: {backup_path}")
        break
    else:
        print(f"  ❌ 不存在: {backup_path}")

if found_backup:
    print(f"\n📦 恢复文件...")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found_backup, target_file)
    print(f"  ✅ 已恢复: {target_file}")
else:
    print("\n❌ 未找到备份")
    print("   需要从本地上传 model.py")
    print("\n📋 上传步骤:")
    print("   1. 打开 VSCode/Cursor 远程连接")
    print("   2. 将本地 model.py 拖拽到远程路径:")
    print(f"      {target_file}")

print("\n" + "=" * 80)

