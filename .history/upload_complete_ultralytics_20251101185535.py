#!/usr/bin/env python3
"""
上传完整的本地 ultralytics 目录到远程服务器
"""

from pathlib import Path
import zipfile
import os

print("=" * 80)
print("📦 准备上传完整 ultralytics 目录")
print("=" * 80)

# 本地路径
local_ultralytics = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics')
output_zip = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics_complete_v8.2.88.zip')

if not local_ultralytics.exists():
    print(f"❌ 本地目录不存在: {local_ultralytics}")
    exit(1)

print(f"\n📂 源目录: {local_ultralytics}")
print(f"📦 目标压缩包: {output_zip}")

# 要排除的文件/目录
exclude_patterns = {
    '__pycache__',
    '*.pyc',
    '*.pyo',
    '*.pyd',
    '.pytest_cache',
    '.git',
    '*.so',
    '*.dll',
}

def should_exclude(path):
    """检查路径是否应该被排除"""
    name = path.name
    for pattern in exclude_patterns:
        if pattern.startswith('*'):
            if name.endswith(pattern[1:]):
                return True
        elif name == pattern:
            return True
    return False

print("\n📝 创建压缩包...")
file_count = 0

with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(local_ultralytics):
        # 过滤目录
        dirs[:] = [d for d in dirs if not should_exclude(Path(root) / d)]
        
        for file in files:
            file_path = Path(root) / file
            
            # 跳过排除的文件
            if should_exclude(file_path):
                continue
            
            # 计算相对路径
            arcname = file_path.relative_to(local_ultralytics.parent)
            
            # 添加到压缩包
            zipf.write(file_path, arcname)
            file_count += 1
            
            if file_count % 100 == 0:
                print(f"  已添加 {file_count} 个文件...")

print(f"\n✅ 压缩包创建完成！")
print(f"   文件数量: {file_count}")
print(f"   文件大小: {output_zip.stat().st_size / 1024 / 1024:.2f} MB")

print("\n" + "=" * 80)
print("📋 上传步骤:")
print("=" * 80)

print("""
1. 使用 Cursor/VSCode 上传压缩包到远程:
   - 将 ultralytics_complete_v8.2.88.zip 拖拽到远程 /root/autodl-tmp/ultralytics-main/

2. 在远程服务器解压:
   cd /root/autodl-tmp/ultralytics-main
   
   # 备份当前版本
   mv ultralytics ultralytics_broken_backup
   
   # 解压
   unzip ultralytics_complete_v8.2.88.zip
   
   # 清理缓存
   rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
   rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache

3. 测试:
   python test_import.py
   python train_yolov8n_baseline.py
""")

print("\n" + "=" * 80)
print("✅ 准备完成！请按照上述步骤上传")
print("=" * 80)

"""
上传完整的本地 ultralytics 目录到远程服务器
"""

from pathlib import Path
import zipfile
import os

print("=" * 80)
print("📦 准备上传完整 ultralytics 目录")
print("=" * 80)

# 本地路径
local_ultralytics = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics')
output_zip = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics_complete_v8.2.88.zip')

if not local_ultralytics.exists():
    print(f"❌ 本地目录不存在: {local_ultralytics}")
    exit(1)

print(f"\n📂 源目录: {local_ultralytics}")
print(f"📦 目标压缩包: {output_zip}")

# 要排除的文件/目录
exclude_patterns = {
    '__pycache__',
    '*.pyc',
    '*.pyo',
    '*.pyd',
    '.pytest_cache',
    '.git',
    '*.so',
    '*.dll',
}

def should_exclude(path):
    """检查路径是否应该被排除"""
    name = path.name
    for pattern in exclude_patterns:
        if pattern.startswith('*'):
            if name.endswith(pattern[1:]):
                return True
        elif name == pattern:
            return True
    return False

print("\n📝 创建压缩包...")
file_count = 0

with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(local_ultralytics):
        # 过滤目录
        dirs[:] = [d for d in dirs if not should_exclude(Path(root) / d)]
        
        for file in files:
            file_path = Path(root) / file
            
            # 跳过排除的文件
            if should_exclude(file_path):
                continue
            
            # 计算相对路径
            arcname = file_path.relative_to(local_ultralytics.parent)
            
            # 添加到压缩包
            zipf.write(file_path, arcname)
            file_count += 1
            
            if file_count % 100 == 0:
                print(f"  已添加 {file_count} 个文件...")

print(f"\n✅ 压缩包创建完成！")
print(f"   文件数量: {file_count}")
print(f"   文件大小: {output_zip.stat().st_size / 1024 / 1024:.2f} MB")

print("\n" + "=" * 80)
print("📋 上传步骤:")
print("=" * 80)

print("""
1. 使用 Cursor/VSCode 上传压缩包到远程:
   - 将 ultralytics_complete_v8.2.88.zip 拖拽到远程 /root/autodl-tmp/ultralytics-main/

2. 在远程服务器解压:
   cd /root/autodl-tmp/ultralytics-main
   
   # 备份当前版本
   mv ultralytics ultralytics_broken_backup
   
   # 解压
   unzip ultralytics_complete_v8.2.88.zip
   
   # 清理缓存
   rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
   rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache

3. 测试:
   python test_import.py
   python train_yolov8n_baseline.py
""")

print("\n" + "=" * 80)
print("✅ 准备完成！请按照上述步骤上传")
print("=" * 80)

