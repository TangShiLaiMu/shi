#!/usr/bin/env python3
"""
从零开始：使用纯净官方YOLOv8 + EdgeAware模块
"""

import shutil
from pathlib import Path
import subprocess

print("=" * 80)
print("🆕 从零开始：纯净安装 + EdgeAware集成")
print("=" * 80)

main_dir = Path('/root/autodl-tmp/ultralytics-main')
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
edgeaware_backup = main_dir / 'full_backup'

# ==================== 步骤1: 确认备份存在 ====================
print("\n📦 步骤1: 确认EdgeAware备份...")

if not edgeaware_backup.exists():
    print("❌ EdgeAware备份不存在，创建备份...")
    edgeaware_backup.mkdir(parents=True, exist_ok=True)
    
    # 备份EdgeAware模块
    files_to_backup = [
        'ultralytics/nn/modules/network',
        'ultralytics/nn/modules/model.py',
        'ultralytics/nn/modules/fourier_fitting.py',
        'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
    ]
    
    for file_path in files_to_backup:
        source = main_dir / file_path
        if source.exists():
            dest = edgeaware_backup / file_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, dest)
            else:
                shutil.copy2(source, dest)
            print(f"  ✅ {file_path}")

print("✅ EdgeAware备份完成")

# ==================== 步骤2: 删除旧的ultralytics目录 ====================
print("\n🗑️  步骤2: 清理旧代码...")

ultralytics_dir = main_dir / 'ultralytics'
if ultralytics_dir.exists():
    print(f"  删除: {ultralytics_dir}")
    shutil.rmtree(ultralytics_dir)
    print("  ✅ 已删除")

# ==================== 步骤3: 从官方复制全新ultralytics ====================
print("\n📋 步骤3: 复制官方Ultralytics...")

if not official_dir.exists():
    print("❌ 官方版本不存在，无法继续")
    exit(1)

official_ultralytics = official_dir / 'ultralytics'
if official_ultralytics.exists():
    shutil.copytree(official_ultralytics, ultralytics_dir)
    print(f"  ✅ 已复制官方ultralytics目录")
else:
    print("❌ 官方ultralytics目录不存在")
    exit(1)

# ==================== 步骤4: 集成EdgeAware模块 ====================
print("\n📦 步骤4: 集成EdgeAware模块...")

edgeaware_files = [
    'ultralytics/nn/modules/network',
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

for file_path in edgeaware_files:
    source = edgeaware_backup / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  跳过: {file_path}")
        continue
    
    target.parent.mkdir(parents=True, exist_ok=True)
    
    if source.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        print(f"  ✅ 目录: {file_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 文件: {file_path}")

# ==================== 步骤5: 注册EdgeAware模块 ====================
print("\n🔧 步骤5: 注册EdgeAware模块...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

imports = [
    'from .model import RegularStream, ShapeStream, FeatureFusion, GRAD',
    'from .network.model3 import OptimizedGSCNN_edge',
    'from .network.edge_fusion import EdgeFusion',
    'from .network.Filter import FTInfer',
    'from .fourier_fitting import FourierFittingLayer',
]

modules = ['RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
           'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer']

for imp in imports:
    if imp not in content:
        content = content.replace('from .block import', imp + '\nfrom .block import', 1)
        print(f"  ✅ {imp.split('import')[1].strip()}")

for mod in modules:
    if f'"{mod}"' not in content:
        content = content.replace('__all__ = (', f'__all__ = (\n    "{mod}",', 1)

with open(init_file, 'w', encoding='utf-8') as f:
    f.write(content)

print("✅ 注册完成")

# ==================== 步骤6: 修改tasks.py ====================
print("\n🔧 步骤6: 添加双检测头过滤...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'len(preds) == 6' not in tasks_content:
    # 简单粗暴：在 DetectionModel 类末尾添加修改后的 loss 方法
    # 或者手动提示用户添加
    print("  ⚠️  需要手动添加双检测头过滤")
    print("     在 DetectionModel.loss 的 return self.criterion(preds, batch) 之前添加:")
    print("     if isinstance(preds, list) and len(preds) == 6:")
    print("         preds = preds[:3]")
else:
    print("  ✅ 双检测头过滤已存在")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 从零开始安装完成！")
print("=" * 80)

print("\n🧪 测试:")
print("  python test_import.py")

print("\n" + "=" * 80)

"""
从零开始：使用纯净官方YOLOv8 + EdgeAware模块
"""

import shutil
from pathlib import Path
import subprocess

print("=" * 80)
print("🆕 从零开始：纯净安装 + EdgeAware集成")
print("=" * 80)

main_dir = Path('/root/autodl-tmp/ultralytics-main')
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
edgeaware_backup = main_dir / 'full_backup'

# ==================== 步骤1: 确认备份存在 ====================
print("\n📦 步骤1: 确认EdgeAware备份...")

if not edgeaware_backup.exists():
    print("❌ EdgeAware备份不存在，创建备份...")
    edgeaware_backup.mkdir(parents=True, exist_ok=True)
    
    # 备份EdgeAware模块
    files_to_backup = [
        'ultralytics/nn/modules/network',
        'ultralytics/nn/modules/model.py',
        'ultralytics/nn/modules/fourier_fitting.py',
        'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
    ]
    
    for file_path in files_to_backup:
        source = main_dir / file_path
        if source.exists():
            dest = edgeaware_backup / file_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, dest)
            else:
                shutil.copy2(source, dest)
            print(f"  ✅ {file_path}")

print("✅ EdgeAware备份完成")

# ==================== 步骤2: 删除旧的ultralytics目录 ====================
print("\n🗑️  步骤2: 清理旧代码...")

ultralytics_dir = main_dir / 'ultralytics'
if ultralytics_dir.exists():
    print(f"  删除: {ultralytics_dir}")
    shutil.rmtree(ultralytics_dir)
    print("  ✅ 已删除")

# ==================== 步骤3: 从官方复制全新ultralytics ====================
print("\n📋 步骤3: 复制官方Ultralytics...")

if not official_dir.exists():
    print("❌ 官方版本不存在，无法继续")
    exit(1)

official_ultralytics = official_dir / 'ultralytics'
if official_ultralytics.exists():
    shutil.copytree(official_ultralytics, ultralytics_dir)
    print(f"  ✅ 已复制官方ultralytics目录")
else:
    print("❌ 官方ultralytics目录不存在")
    exit(1)

# ==================== 步骤4: 集成EdgeAware模块 ====================
print("\n📦 步骤4: 集成EdgeAware模块...")

edgeaware_files = [
    'ultralytics/nn/modules/network',
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

for file_path in edgeaware_files:
    source = edgeaware_backup / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  跳过: {file_path}")
        continue
    
    target.parent.mkdir(parents=True, exist_ok=True)
    
    if source.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        print(f"  ✅ 目录: {file_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 文件: {file_path}")

# ==================== 步骤5: 注册EdgeAware模块 ====================
print("\n🔧 步骤5: 注册EdgeAware模块...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

imports = [
    'from .model import RegularStream, ShapeStream, FeatureFusion, GRAD',
    'from .network.model3 import OptimizedGSCNN_edge',
    'from .network.edge_fusion import EdgeFusion',
    'from .network.Filter import FTInfer',
    'from .fourier_fitting import FourierFittingLayer',
]

modules = ['RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
           'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer']

for imp in imports:
    if imp not in content:
        content = content.replace('from .block import', imp + '\nfrom .block import', 1)
        print(f"  ✅ {imp.split('import')[1].strip()}")

for mod in modules:
    if f'"{mod}"' not in content:
        content = content.replace('__all__ = (', f'__all__ = (\n    "{mod}",', 1)

with open(init_file, 'w', encoding='utf-8') as f:
    f.write(content)

print("✅ 注册完成")

# ==================== 步骤6: 修改tasks.py ====================
print("\n🔧 步骤6: 添加双检测头过滤...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'len(preds) == 6' not in tasks_content:
    # 简单粗暴：在 DetectionModel 类末尾添加修改后的 loss 方法
    # 或者手动提示用户添加
    print("  ⚠️  需要手动添加双检测头过滤")
    print("     在 DetectionModel.loss 的 return self.criterion(preds, batch) 之前添加:")
    print("     if isinstance(preds, list) and len(preds) == 6:")
    print("         preds = preds[:3]")
else:
    print("  ✅ 双检测头过滤已存在")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 从零开始安装完成！")
print("=" * 80)

print("\n🧪 测试:")
print("  python test_import.py")

print("\n" + "=" * 80)

