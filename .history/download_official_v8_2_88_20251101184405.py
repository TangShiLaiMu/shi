#!/usr/bin/env python3
"""
从 GitHub 官方仓库下载 Ultralytics v8.2.88
"""

import subprocess
import sys
from pathlib import Path

print("=" * 80)
print("📥 下载 Ultralytics v8.2.88 官方版本")
print("=" * 80)

# 目标目录
target_dir = Path("ultralytics-official-v8.2.88")

if target_dir.exists():
    print(f"\n⚠️  目录已存在: {target_dir}")
    response = input("是否删除并重新下载? (y/n): ")
    if response.lower() == 'y':
        import shutil
        shutil.rmtree(target_dir)
        print("✅ 已删除旧目录")
    else:
        print("❌ 取消下载")
        sys.exit(0)

print(f"\n📂 下载到: {target_dir.absolute()}")
print(f"🌐 源: https://github.com/ultralytics/ultralytics")
print(f"🏷️  版本: v8.2.88")

# 克隆特定版本
print("\n⏬ 正在下载...")

try:
    # 方法1: 克隆并切换到特定 tag
    subprocess.run([
        'git', 'clone',
        '--branch', 'v8.2.88',
        '--depth', '1',  # 只下载这个版本，节省时间
        'https://github.com/ultralytics/ultralytics.git',
        str(target_dir)
    ], check=True)
    
    print(f"\n✅ 下载完成！")
    print(f"📂 位置: {target_dir.absolute()}")
    
    # 显示版本信息
    version_file = target_dir / 'ultralytics' / '__init__.py'
    if version_file.exists():
        with open(version_file, 'r') as f:
            for line in f:
                if '__version__' in line:
                    print(f"🏷️  版本确认: {line.strip()}")
                    break
    
    print("\n📋 下一步:")
    print(f"  1. 查看下载的文件:")
    print(f"     cd {target_dir}")
    print(f"     ls")
    print(f"\n  2. 复制 ultralytics 目录到你的项目:")
    print(f"     cp -r {target_dir}/ultralytics /path/to/your/project/")
    
except subprocess.CalledProcessError as e:
    print(f"\n❌ 下载失败: {e}")
    print("\n💡 备选方案:")
    print("  1. 手动下载压缩包:")
    print("     https://github.com/ultralytics/ultralytics/archive/refs/tags/v8.2.88.zip")
    print("\n  2. 使用浅克隆:")
    print("     git clone https://github.com/ultralytics/ultralytics.git")
    print("     cd ultralytics")
    print("     git checkout v8.2.88")
    
except Exception as e:
    print(f"\n❌ 错误: {e}")

print("\n" + "=" * 80)

