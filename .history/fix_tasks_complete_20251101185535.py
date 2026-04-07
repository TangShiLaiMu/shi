#!/usr/bin/env python3
"""替换 tasks.py 并重新添加双检测头过滤逻辑"""

import shutil
from pathlib import Path
import re

print("=" * 80)
print("🔧 修复 tasks.py")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    print(f"   路径: {official_dir}")
    exit(1)

# 文件路径
source_file = official_dir / 'ultralytics/nn/tasks.py'
target_file = main_dir / 'ultralytics/nn/tasks.py'
backup_file = main_dir / 'ultralytics/nn/tasks.py.backup'

# 检查源文件
if not source_file.exists():
    print(f"\n❌ 错误: 官方 tasks.py 不存在")
    exit(1)

print(f"✅ 找到官方版本: {source_file}")

# 备份当前文件
if target_file.exists():
    print(f"\n📦 备份当前 tasks.py...")
    shutil.copy2(target_file, backup_file)
    print(f"   ✅ 已备份到: {backup_file}")

# 替换文件
print(f"\n📝 替换 tasks.py...")
shutil.copy2(source_file, target_file)
print(f"   ✅ 已替换")

# 读取文件内容
print(f"\n🔧 添加双检测头过滤逻辑...")
with open(target_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有双检测头过滤
if 'len(preds) == 6' in content:
    print(f"   ℹ️  双检测头过滤已存在，跳过")
else:
    # 查找 DetectionModel 类的 loss 方法
    # 在 return self.criterion(preds, batch) 之前添加过滤逻辑
    
    # 方法1: 使用正则表达式查找
    pattern = r'(def loss\(self, batch, preds=None\):.*?)(return self\.criterion\(preds, batch\))'
    
    # 查找所有匹配
    matches = list(re.finditer(pattern, content, re.DOTALL))
    
    if matches:
        # 找到最后一个匹配（通常是 DetectionModel 的）
        match = matches[-1]
        
        # 构建插入的代码
        indent = ' ' * 8
        insert_code = f'''
{indent}# ✅ EdgeAware: Filter dual-head outputs
{indent}# If preds contains 6 tensors (Detect 3 + FTInfer 3), use only Detect head
{indent}if isinstance(preds, list) and len(preds) == 6:
{indent}    preds = preds[:3]  # Use only Detect head (P3, P4, P5)

{indent}'''
        
        # 在 return 之前插入
        new_content = (
            content[:match.end(1)] +
            insert_code +
            content[match.end(1):]
        )
        
        # 写入文件
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        print(f"   ✅ 已添加双检测头过滤逻辑")
    else:
        print(f"   ⚠️  未找到合适的插入位置")
        print(f"   需要手动添加双检测头过滤逻辑")

# 验证
print(f"\n🔍 验证修复...")
if target_file.exists():
    file_size = target_file.stat().st_size
    print(f"   ✅ 文件存在，大小: {file_size} bytes")
    
    # 检查是否包含双检测头逻辑
    with open(target_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    if 'len(preds) == 6' in content:
        print(f"   ✅ 双检测头过滤逻辑已添加")
    else:
        print(f"   ⚠️  双检测头过滤逻辑未找到")
else:
    print(f"   ❌ 文件不存在！")

# 完成
print("\n" + "=" * 80)
print("✅ tasks.py 修复完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py  # 测试导入")

print("\n💡 如果导入成功:")
print("   python train_yolov8n_baseline.py  # 测试训练")

print("\n" + "=" * 80)

"""替换 tasks.py 并重新添加双检测头过滤逻辑"""

import shutil
from pathlib import Path
import re

print("=" * 80)
print("🔧 修复 tasks.py")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    print(f"   路径: {official_dir}")
    exit(1)

# 文件路径
source_file = official_dir / 'ultralytics/nn/tasks.py'
target_file = main_dir / 'ultralytics/nn/tasks.py'
backup_file = main_dir / 'ultralytics/nn/tasks.py.backup'

# 检查源文件
if not source_file.exists():
    print(f"\n❌ 错误: 官方 tasks.py 不存在")
    exit(1)

print(f"✅ 找到官方版本: {source_file}")

# 备份当前文件
if target_file.exists():
    print(f"\n📦 备份当前 tasks.py...")
    shutil.copy2(target_file, backup_file)
    print(f"   ✅ 已备份到: {backup_file}")

# 替换文件
print(f"\n📝 替换 tasks.py...")
shutil.copy2(source_file, target_file)
print(f"   ✅ 已替换")

# 读取文件内容
print(f"\n🔧 添加双检测头过滤逻辑...")
with open(target_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有双检测头过滤
if 'len(preds) == 6' in content:
    print(f"   ℹ️  双检测头过滤已存在，跳过")
else:
    # 查找 DetectionModel 类的 loss 方法
    # 在 return self.criterion(preds, batch) 之前添加过滤逻辑
    
    # 方法1: 使用正则表达式查找
    pattern = r'(def loss\(self, batch, preds=None\):.*?)(return self\.criterion\(preds, batch\))'
    
    # 查找所有匹配
    matches = list(re.finditer(pattern, content, re.DOTALL))
    
    if matches:
        # 找到最后一个匹配（通常是 DetectionModel 的）
        match = matches[-1]
        
        # 构建插入的代码
        indent = ' ' * 8
        insert_code = f'''
{indent}# ✅ EdgeAware: Filter dual-head outputs
{indent}# If preds contains 6 tensors (Detect 3 + FTInfer 3), use only Detect head
{indent}if isinstance(preds, list) and len(preds) == 6:
{indent}    preds = preds[:3]  # Use only Detect head (P3, P4, P5)

{indent}'''
        
        # 在 return 之前插入
        new_content = (
            content[:match.end(1)] +
            insert_code +
            content[match.end(1):]
        )
        
        # 写入文件
        with open(target_file, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        print(f"   ✅ 已添加双检测头过滤逻辑")
    else:
        print(f"   ⚠️  未找到合适的插入位置")
        print(f"   需要手动添加双检测头过滤逻辑")

# 验证
print(f"\n🔍 验证修复...")
if target_file.exists():
    file_size = target_file.stat().st_size
    print(f"   ✅ 文件存在，大小: {file_size} bytes")
    
    # 检查是否包含双检测头逻辑
    with open(target_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    if 'len(preds) == 6' in content:
        print(f"   ✅ 双检测头过滤逻辑已添加")
    else:
        print(f"   ⚠️  双检测头过滤逻辑未找到")
else:
    print(f"   ❌ 文件不存在！")

# 完成
print("\n" + "=" * 80)
print("✅ tasks.py 修复完成！")
print("=" * 80)

print("\n📋 下一步:")
print("   python test_import.py  # 测试导入")

print("\n💡 如果导入成功:")
print("   python train_yolov8n_baseline.py  # 测试训练")

print("\n" + "=" * 80)

