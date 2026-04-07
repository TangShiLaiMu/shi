#!/usr/bin/env python3
"""
回滚到旧版本：恢复所有.backup文件
"""

import shutil
from pathlib import Path
import subprocess

print("=" * 80)
print("🔄 回滚到旧版本")
print("=" * 80)

main_dir = Path('/root/autodl-tmp/ultralytics-main')

# ==================== 步骤1: 查找所有备份文件 ====================
print("\n🔍 步骤1: 查找备份文件...")

backup_files = list(main_dir.rglob('*.backup'))
print(f"找到 {len(backup_files)} 个备份文件:")

if not backup_files:
    print("\n❌ 未找到备份文件")
    print("尝试使用 git 恢复...")
else:
    for backup in sorted(backup_files):
        rel_path = backup.relative_to(main_dir)
        print(f"  📦 {rel_path}")

# ==================== 步骤2: 恢复备份文件 ====================
if backup_files:
    print("\n🔄 步骤2: 恢复备份文件...")
    
    for backup in backup_files:
        # 目标文件（去掉.backup后缀）
        target = backup.with_suffix('') if backup.suffix == '.backup' else backup.parent / backup.stem
        
        # 如果原文件名包含多个后缀（如 .py.backup）
        if str(backup).endswith('.py.backup'):
            target = Path(str(backup).replace('.backup', ''))
        
        print(f"\n  恢复: {target.name}")
        print(f"    从: {backup.relative_to(main_dir)}")
        print(f"    到: {target.relative_to(main_dir)}")
        
        # 备份当前文件（如果存在）
        if target.exists():
            current_backup = Path(str(target) + '.current')
            shutil.copy2(target, current_backup)
            print(f"    已备份当前版本到: {current_backup.name}")
        
        # 恢复
        shutil.copy2(backup, target)
        print(f"    ✅ 已恢复")

# ==================== 步骤3: 使用 git 恢复 ====================
print("\n" + "=" * 80)
print("🔄 步骤3: 使用 git 恢复（如果有 .git 目录）")
print("=" * 80)

git_dir = main_dir / '.git'

if git_dir.exists():
    print("\n✅ 检测到 git 仓库")
    print("\n可用的恢复选项:")
    print("  1. 恢复所有修改的文件:")
    print("     git checkout -- .")
    print("\n  2. 硬重置到最后一次提交:")
    print("     git reset --hard HEAD")
    print("\n  3. 查看修改状态:")
    print("     git status")
    
    response = input("\n是否执行 git 恢复? (y/n): ")
    
    if response.lower() == 'y':
        print("\n选择恢复方式:")
        print("  1. git checkout -- . (恢复修改的文件)")
        print("  2. git reset --hard HEAD (完全重置)")
        
        choice = input("输入选项 (1/2): ")
        
        try:
            if choice == '1':
                subprocess.run(['git', 'checkout', '--', '.'], cwd=main_dir, check=True)
                print("✅ 已使用 git checkout 恢复文件")
            elif choice == '2':
                subprocess.run(['git', 'reset', '--hard', 'HEAD'], cwd=main_dir, check=True)
                print("✅ 已使用 git reset 硬重置")
            else:
                print("⚠️  无效选项")
        except subprocess.CalledProcessError as e:
            print(f"❌ git 命令执行失败: {e}")
else:
    print("\n⚠️  未检测到 git 仓库")
    print("   无法使用 git 恢复")

# ==================== 步骤4: 手动恢复指导 ====================
print("\n" + "=" * 80)
print("📋 步骤4: 手动恢复关键文件")
print("=" * 80)

critical_files = [
    'ultralytics/utils/tal.py',
    'ultralytics/utils/loss.py',
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/tasks.py',
]

print("\n关键文件列表:")
for file_path in critical_files:
    full_path = main_dir / file_path
    backup_path = Path(str(full_path) + '.backup')
    
    if backup_path.exists():
        print(f"  ✅ {file_path} (有备份)")
    else:
        print(f"  ⚠️  {file_path} (无备份)")

print("\n如果需要手动恢复某个文件:")
print("  mv <file>.backup <file>")
print("\n例如:")
print("  mv ultralytics/utils/tal.py.backup ultralytics/utils/tal.py")

# ==================== 步骤5: 清理缓存 ====================
print("\n" + "=" * 80)
print("🗑️  步骤5: 清理缓存")
print("=" * 80)

cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    cache_path = Path(cache)
    if cache_path.exists():
        cache_path.unlink()
        print(f"  ✅ 已删除: {cache}")
    else:
        print(f"  ℹ️  不存在: {cache}")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 回滚完成！")
print("=" * 80)

print("\n🧪 测试:")
print("  python test_import.py")

print("\n💡 如果仍有问题:")
print("  1. 检查 git status")
print("  2. 查看哪些文件被修改")
print("  3. 手动恢复关键文件")

print("\n" + "=" * 80)

"""
回滚到旧版本：恢复所有.backup文件
"""

import shutil
from pathlib import Path
import subprocess

print("=" * 80)
print("🔄 回滚到旧版本")
print("=" * 80)

main_dir = Path('/root/autodl-tmp/ultralytics-main')

# ==================== 步骤1: 查找所有备份文件 ====================
print("\n🔍 步骤1: 查找备份文件...")

backup_files = list(main_dir.rglob('*.backup'))
print(f"找到 {len(backup_files)} 个备份文件:")

if not backup_files:
    print("\n❌ 未找到备份文件")
    print("尝试使用 git 恢复...")
else:
    for backup in sorted(backup_files):
        rel_path = backup.relative_to(main_dir)
        print(f"  📦 {rel_path}")

# ==================== 步骤2: 恢复备份文件 ====================
if backup_files:
    print("\n🔄 步骤2: 恢复备份文件...")
    
    for backup in backup_files:
        # 目标文件（去掉.backup后缀）
        target = backup.with_suffix('') if backup.suffix == '.backup' else backup.parent / backup.stem
        
        # 如果原文件名包含多个后缀（如 .py.backup）
        if str(backup).endswith('.py.backup'):
            target = Path(str(backup).replace('.backup', ''))
        
        print(f"\n  恢复: {target.name}")
        print(f"    从: {backup.relative_to(main_dir)}")
        print(f"    到: {target.relative_to(main_dir)}")
        
        # 备份当前文件（如果存在）
        if target.exists():
            current_backup = Path(str(target) + '.current')
            shutil.copy2(target, current_backup)
            print(f"    已备份当前版本到: {current_backup.name}")
        
        # 恢复
        shutil.copy2(backup, target)
        print(f"    ✅ 已恢复")

# ==================== 步骤3: 使用 git 恢复 ====================
print("\n" + "=" * 80)
print("🔄 步骤3: 使用 git 恢复（如果有 .git 目录）")
print("=" * 80)

git_dir = main_dir / '.git'

if git_dir.exists():
    print("\n✅ 检测到 git 仓库")
    print("\n可用的恢复选项:")
    print("  1. 恢复所有修改的文件:")
    print("     git checkout -- .")
    print("\n  2. 硬重置到最后一次提交:")
    print("     git reset --hard HEAD")
    print("\n  3. 查看修改状态:")
    print("     git status")
    
    response = input("\n是否执行 git 恢复? (y/n): ")
    
    if response.lower() == 'y':
        print("\n选择恢复方式:")
        print("  1. git checkout -- . (恢复修改的文件)")
        print("  2. git reset --hard HEAD (完全重置)")
        
        choice = input("输入选项 (1/2): ")
        
        try:
            if choice == '1':
                subprocess.run(['git', 'checkout', '--', '.'], cwd=main_dir, check=True)
                print("✅ 已使用 git checkout 恢复文件")
            elif choice == '2':
                subprocess.run(['git', 'reset', '--hard', 'HEAD'], cwd=main_dir, check=True)
                print("✅ 已使用 git reset 硬重置")
            else:
                print("⚠️  无效选项")
        except subprocess.CalledProcessError as e:
            print(f"❌ git 命令执行失败: {e}")
else:
    print("\n⚠️  未检测到 git 仓库")
    print("   无法使用 git 恢复")

# ==================== 步骤4: 手动恢复指导 ====================
print("\n" + "=" * 80)
print("📋 步骤4: 手动恢复关键文件")
print("=" * 80)

critical_files = [
    'ultralytics/utils/tal.py',
    'ultralytics/utils/loss.py',
    'ultralytics/nn/modules/head.py',
    'ultralytics/nn/tasks.py',
]

print("\n关键文件列表:")
for file_path in critical_files:
    full_path = main_dir / file_path
    backup_path = Path(str(full_path) + '.backup')
    
    if backup_path.exists():
        print(f"  ✅ {file_path} (有备份)")
    else:
        print(f"  ⚠️  {file_path} (无备份)")

print("\n如果需要手动恢复某个文件:")
print("  mv <file>.backup <file>")
print("\n例如:")
print("  mv ultralytics/utils/tal.py.backup ultralytics/utils/tal.py")

# ==================== 步骤5: 清理缓存 ====================
print("\n" + "=" * 80)
print("🗑️  步骤5: 清理缓存")
print("=" * 80)

cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    cache_path = Path(cache)
    if cache_path.exists():
        cache_path.unlink()
        print(f"  ✅ 已删除: {cache}")
    else:
        print(f"  ℹ️  不存在: {cache}")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 回滚完成！")
print("=" * 80)

print("\n🧪 测试:")
print("  python test_import.py")

print("\n💡 如果仍有问题:")
print("  1. 检查 git status")
print("  2. 查看哪些文件被修改")
print("  3. 手动恢复关键文件")

print("\n" + "=" * 80)

