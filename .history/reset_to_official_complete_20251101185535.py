#!/usr/bin/env python3
"""
彻底重置：替换所有核心Ultralytics文件为官方版本，
然后恢复EdgeAware自定义模块并添加集成代码
"""

import shutil
from pathlib import Path
import re

print("=" * 80)
print("🔄 彻底重置并集成EdgeAware")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')
backup_dir = main_dir / 'full_backup'

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# ==================== 步骤1: 备份EdgeAware模块 ====================
print("\n" + "=" * 80)
print("📦 步骤1: 备份EdgeAware自定义模块")
print("=" * 80)

if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

edgeaware_files = [
    'ultralytics/nn/modules/network',  # 整个network目录
    'ultralytics/nn/modules/model.py',  # GSCNN组件
    'ultralytics/nn/modules/fourier_fitting.py',  # 傅里叶拟合
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',  # 模型配置
]

for file_path in edgeaware_files:
    source = main_dir / file_path
    if source.exists():
        dest = backup_dir / file_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
            print(f"  ✅ 已备份目录: {file_path}")
        else:
            shutil.copy2(source, dest)
            print(f"  ✅ 已备份文件: {file_path}")
    else:
        print(f"  ⚠️  不存在: {file_path}")

# ==================== 步骤2: 替换核心目录和文件 ====================
print("\n" + "=" * 80)
print("📝 步骤2: 替换核心Ultralytics文件为官方版本")
print("=" * 80)

# 要替换的目录
dirs_to_replace = [
    'ultralytics/utils',
    'ultralytics/nn/modules',
]

for dir_path in dirs_to_replace:
    source = official_dir / dir_path
    target = main_dir / dir_path
    
    if not source.exists():
        print(f"  ⚠️  官方目录不存在: {dir_path}")
        continue
    
    if target.exists():
        shutil.rmtree(target)
    
    shutil.copytree(source, target)
    print(f"  ✅ 已替换: {dir_path}")

# 要替换的单个文件
files_to_replace = [
    'ultralytics/nn/tasks.py',
    'ultralytics/nn/__init__.py',
]

for file_path in files_to_replace:
    source = official_dir / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  官方文件不存在: {file_path}")
        continue
    
    if target.exists():
        shutil.copy2(target, str(target) + '.backup')
    
    shutil.copy2(source, target)
    print(f"  ✅ 已替换: {file_path}")

# ==================== 步骤3: 恢复EdgeAware模块 ====================
print("\n" + "=" * 80)
print("📦 步骤3: 恢复EdgeAware自定义模块")
print("=" * 80)

for file_path in edgeaware_files:
    source = backup_dir / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  备份不存在: {file_path}")
        continue
    
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
        print(f"  ✅ 已恢复目录: {file_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 已恢复文件: {file_path}")

# ==================== 步骤4: 更新 __init__.py ====================
print("\n" + "=" * 80)
print("🔧 步骤4: 注册EdgeAware模块")
print("=" * 80)

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 要添加的导入
imports = [
    'from .model import RegularStream, ShapeStream, FeatureFusion, GRAD',
    'from .network.model3 import OptimizedGSCNN_edge',
    'from .network.edge_fusion import EdgeFusion',
    'from .network.Filter import FTInfer',
    'from .fourier_fitting import FourierFittingLayer',
]

modules = ['RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
           'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer']

# 添加导入
for imp in imports:
    if imp not in content:
        # 在 from .block import 之后添加
        if 'from .block import' in content:
            content = content.replace('from .block import', imp + '\nfrom .block import', 1)
            print(f"  ✅ 已添加导入: {imp.split('import')[1].strip()}")

# 添加到 __all__
for mod in modules:
    if f'"{mod}"' not in content and f"'{mod}'" not in content:
        content = content.replace('__all__ = (', f'__all__ = (\n    "{mod}",', 1)
        print(f"  ✅ 已添加到__all__: {mod}")

with open(init_file, 'w', encoding='utf-8') as f:
    f.write(content)

# ==================== 步骤5: 修复 tasks.py ====================
print("\n" + "=" * 80)
print("🔧 步骤5: 添加双检测头过滤逻辑到 tasks.py")
print("=" * 80)

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'len(preds) == 6' not in tasks_content:
    # 在 DetectionModel.loss 的 return 之前添加过滤
    pattern = r'(class DetectionModel.*?def loss\(self, batch, preds=None\):.*?)(return self\.criterion\(preds, batch\))'
    
    matches = list(re.finditer(pattern, tasks_content, re.DOTALL))
    
    if matches:
        match = matches[-1]
        indent = ' ' * 8
        insert_code = f'''
{indent}# ✅ EdgeAware: Filter dual-head outputs
{indent}if isinstance(preds, list) and len(preds) == 6:
{indent}    preds = preds[:3]

{indent}'''
        tasks_content = (
            tasks_content[:match.end(1)] +
            insert_code +
            tasks_content[match.end(1):]
        )
        
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(tasks_content)
        
        print(f"  ✅ 已添加双检测头过滤")
    else:
        print(f"  ⚠️  未找到插入位置，需要手动添加")
else:
    print(f"  ℹ️  双检测头过滤已存在")

# ==================== 步骤6: 清理缓存 ====================
print("\n" + "=" * 80)
print("🗑️  步骤6: 清理缓存")
print("=" * 80)

cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    if Path(cache).exists():
        Path(cache).unlink()
        print(f"  ✅ 已删除: {cache}")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 彻底重置完成！")
print("=" * 80)

print("\n📋 已完成:")
print("  1. ✅ 备份EdgeAware模块")
print("  2. ✅ 替换utils/和nn/为官方版本")
print("  3. ✅ 恢复EdgeAware自定义模块")
print("  4. ✅ 注册EdgeAware模块")
print("  5. ✅ 添加双检测头过滤")
print("  6. ✅ 清理缓存")

print("\n🧪 测试步骤:")
print("  1. python test_import.py")
print("  2. python train_yolov8n_baseline.py")
print("  3. python train_edgeaware_final.py")

print("\n" + "=" * 80)

"""
彻底重置：替换所有核心Ultralytics文件为官方版本，
然后恢复EdgeAware自定义模块并添加集成代码
"""

import shutil
from pathlib import Path
import re

print("=" * 80)
print("🔄 彻底重置并集成EdgeAware")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')
backup_dir = main_dir / 'full_backup'

if not official_dir.exists():
    print(f"\n❌ 错误: 官方版本不存在")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# ==================== 步骤1: 备份EdgeAware模块 ====================
print("\n" + "=" * 80)
print("📦 步骤1: 备份EdgeAware自定义模块")
print("=" * 80)

if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

edgeaware_files = [
    'ultralytics/nn/modules/network',  # 整个network目录
    'ultralytics/nn/modules/model.py',  # GSCNN组件
    'ultralytics/nn/modules/fourier_fitting.py',  # 傅里叶拟合
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',  # 模型配置
]

for file_path in edgeaware_files:
    source = main_dir / file_path
    if source.exists():
        dest = backup_dir / file_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
            print(f"  ✅ 已备份目录: {file_path}")
        else:
            shutil.copy2(source, dest)
            print(f"  ✅ 已备份文件: {file_path}")
    else:
        print(f"  ⚠️  不存在: {file_path}")

# ==================== 步骤2: 替换核心目录和文件 ====================
print("\n" + "=" * 80)
print("📝 步骤2: 替换核心Ultralytics文件为官方版本")
print("=" * 80)

# 要替换的目录
dirs_to_replace = [
    'ultralytics/utils',
    'ultralytics/nn/modules',
]

for dir_path in dirs_to_replace:
    source = official_dir / dir_path
    target = main_dir / dir_path
    
    if not source.exists():
        print(f"  ⚠️  官方目录不存在: {dir_path}")
        continue
    
    if target.exists():
        shutil.rmtree(target)
    
    shutil.copytree(source, target)
    print(f"  ✅ 已替换: {dir_path}")

# 要替换的单个文件
files_to_replace = [
    'ultralytics/nn/tasks.py',
    'ultralytics/nn/__init__.py',
]

for file_path in files_to_replace:
    source = official_dir / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  官方文件不存在: {file_path}")
        continue
    
    if target.exists():
        shutil.copy2(target, str(target) + '.backup')
    
    shutil.copy2(source, target)
    print(f"  ✅ 已替换: {file_path}")

# ==================== 步骤3: 恢复EdgeAware模块 ====================
print("\n" + "=" * 80)
print("📦 步骤3: 恢复EdgeAware自定义模块")
print("=" * 80)

for file_path in edgeaware_files:
    source = backup_dir / file_path
    target = main_dir / file_path
    
    if not source.exists():
        print(f"  ⚠️  备份不存在: {file_path}")
        continue
    
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
        print(f"  ✅ 已恢复目录: {file_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 已恢复文件: {file_path}")

# ==================== 步骤4: 更新 __init__.py ====================
print("\n" + "=" * 80)
print("🔧 步骤4: 注册EdgeAware模块")
print("=" * 80)

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 要添加的导入
imports = [
    'from .model import RegularStream, ShapeStream, FeatureFusion, GRAD',
    'from .network.model3 import OptimizedGSCNN_edge',
    'from .network.edge_fusion import EdgeFusion',
    'from .network.Filter import FTInfer',
    'from .fourier_fitting import FourierFittingLayer',
]

modules = ['RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
           'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer']

# 添加导入
for imp in imports:
    if imp not in content:
        # 在 from .block import 之后添加
        if 'from .block import' in content:
            content = content.replace('from .block import', imp + '\nfrom .block import', 1)
            print(f"  ✅ 已添加导入: {imp.split('import')[1].strip()}")

# 添加到 __all__
for mod in modules:
    if f'"{mod}"' not in content and f"'{mod}'" not in content:
        content = content.replace('__all__ = (', f'__all__ = (\n    "{mod}",', 1)
        print(f"  ✅ 已添加到__all__: {mod}")

with open(init_file, 'w', encoding='utf-8') as f:
    f.write(content)

# ==================== 步骤5: 修复 tasks.py ====================
print("\n" + "=" * 80)
print("🔧 步骤5: 添加双检测头过滤逻辑到 tasks.py")
print("=" * 80)

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'len(preds) == 6' not in tasks_content:
    # 在 DetectionModel.loss 的 return 之前添加过滤
    pattern = r'(class DetectionModel.*?def loss\(self, batch, preds=None\):.*?)(return self\.criterion\(preds, batch\))'
    
    matches = list(re.finditer(pattern, tasks_content, re.DOTALL))
    
    if matches:
        match = matches[-1]
        indent = ' ' * 8
        insert_code = f'''
{indent}# ✅ EdgeAware: Filter dual-head outputs
{indent}if isinstance(preds, list) and len(preds) == 6:
{indent}    preds = preds[:3]

{indent}'''
        tasks_content = (
            tasks_content[:match.end(1)] +
            insert_code +
            tasks_content[match.end(1):]
        )
        
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(tasks_content)
        
        print(f"  ✅ 已添加双检测头过滤")
    else:
        print(f"  ⚠️  未找到插入位置，需要手动添加")
else:
    print(f"  ℹ️  双检测头过滤已存在")

# ==================== 步骤6: 清理缓存 ====================
print("\n" + "=" * 80)
print("🗑️  步骤6: 清理缓存")
print("=" * 80)

cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    if Path(cache).exists():
        Path(cache).unlink()
        print(f"  ✅ 已删除: {cache}")

# ==================== 完成 ====================
print("\n" + "=" * 80)
print("✅ 彻底重置完成！")
print("=" * 80)

print("\n📋 已完成:")
print("  1. ✅ 备份EdgeAware模块")
print("  2. ✅ 替换utils/和nn/为官方版本")
print("  3. ✅ 恢复EdgeAware自定义模块")
print("  4. ✅ 注册EdgeAware模块")
print("  5. ✅ 添加双检测头过滤")
print("  6. ✅ 清理缓存")

print("\n🧪 测试步骤:")
print("  1. python test_import.py")
print("  2. python train_yolov8n_baseline.py")
print("  3. python train_edgeaware_final.py")

print("\n" + "=" * 80)

