#!/usr/bin/env python3
"""
手动粘贴 model.py 内容到远程服务器
使用方法：
1. 复制本地 model.py 的全部内容
2. 在远程服务器运行此脚本
3. 按提示粘贴内容
"""

from pathlib import Path

print("=" * 80)
print("📝 手动创建 model.py")
print("=" * 80)

target_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/model.py')

if target_file.exists():
    print(f"\n⚠️  文件已存在: {target_file}")
    response = input("是否覆盖? (y/n): ")
    if response.lower() != 'y':
        print("已取消")
        exit(0)

print("\n📋 请按以下步骤操作:")
print("   1. 打开本地 model.py")
print("   2. 复制全部内容 (Ctrl+A, Ctrl+C)")
print("   3. 创建一个临时文件:")
print("      nano /root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/model.py")
print("   4. 粘贴内容 (右键 → 粘贴)")
print("   5. 保存 (Ctrl+O, Enter, Ctrl+X)")
print("\n或者使用 VSCode/Cursor 的文件同步功能直接拖拽上传")

print("\n" + "=" * 80)
print("⚠️  注意：model.py 包含 615 行代码")
print("   建议使用 VSCode/Cursor 的文件拖拽功能上传")
print("=" * 80)

"""
手动粘贴 model.py 内容到远程服务器
使用方法：
1. 复制本地 model.py 的全部内容
2. 在远程服务器运行此脚本
3. 按提示粘贴内容
"""

from pathlib import Path

print("=" * 80)
print("📝 手动创建 model.py")
print("=" * 80)

target_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/model.py')

if target_file.exists():
    print(f"\n⚠️  文件已存在: {target_file}")
    response = input("是否覆盖? (y/n): ")
    if response.lower() != 'y':
        print("已取消")
        exit(0)

print("\n📋 请按以下步骤操作:")
print("   1. 打开本地 model.py")
print("   2. 复制全部内容 (Ctrl+A, Ctrl+C)")
print("   3. 创建一个临时文件:")
print("      nano /root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/model.py")
print("   4. 粘贴内容 (右键 → 粘贴)")
print("   5. 保存 (Ctrl+O, Enter, Ctrl+X)")
print("\n或者使用 VSCode/Cursor 的文件同步功能直接拖拽上传")

print("\n" + "=" * 80)
print("⚠️  注意：model.py 包含 615 行代码")
print("   建议使用 VSCode/Cursor 的文件拖拽功能上传")
print("=" * 80)

