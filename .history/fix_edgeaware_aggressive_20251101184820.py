#!/usr/bin/env python3
"""
激进修复：替换整个nn/modules/和utils/，只保留EdgeAware自定义模块
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware激进修复（替换nn/modules/和utils/）")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"❌ 官方版本不存在")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# 步骤1: 备份EdgeAware模块
print("\n📦 步骤1: 备份EdgeAware自定义模块...")

backup_dir = main_dir / 'edgeaware_backup'
if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

edgeaware_modules = [
    'ultralytics/nn/modules/network',
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

for module_path in edgeaware_modules:
    source = main_dir / module_path
    if source.exists():
        dest = backup_dir / module_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
        else:
            shutil.copy2(source, dest)
        print(f"  ✅ 已备份: {module_path}")

# 步骤2: 替换整个目录
print("\n📝 步骤2: 替换utils/和nn/modules/...")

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
    
    # 删除旧目录
    if target.exists():
        shutil.rmtree(target)
    
    # 复制官方版本
    shutil.copytree(source, target)
    print(f"  ✅ 已替换: {dir_path}")

# 步骤3: 恢复EdgeAware模块
print("\n📦 步骤3: 恢复EdgeAware自定义模块...")

for module_path in edgeaware_modules:
    source = backup_dir / module_path
    target = main_dir / module_path
    
    if not source.exists():
        continue
    
    # 删除目标（如果存在）
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    
    # 恢复
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    print(f"  ✅ 已恢复: {module_path}")

# 步骤4: 更新__init__.py注册EdgeAware模块
print("\n🔧 步骤4: 注册EdgeAware模块...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 需要添加的导入
imports_to_add = [
    'from .network.model3 import OptimizedGSCNN_edge',
    'from .network.edge_fusion import EdgeFusion',
    'from .network.Filter import FTInfer',
    'from .fourier_fitting import FourierFittingLayer',
]

modules_to_add = ['OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer']

# 添加导入
for import_line in imports_to_add:
    if import_line not in content:
        # 在from .block import之后添加
        content = content.replace(
            'from .block import',
            import_line + '\nfrom .block import',
            1
        )
        print(f"  ✅ 已添加: {import_line}")

# 添加到__all__
for module in modules_to_add:
    if f'"{module}"' not in content and f"'{module}'" not in content:
        # 在__all__的第一行后添加
        content = content.replace(
            '__all__ = (',
            f'__all__ = (\n    "{module}",',
            1
        )
        print(f"  ✅ 已添加到__all__: {module}")

with open(init_file, 'w', encoding='utf-8') as f:
    f.write(content)

print("✅ __init__.py已更新")

# 步骤5: 修复tasks.py
print("\n🔧 步骤5: 修复tasks.py...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

if 'len(preds) == 6' not in tasks_content:
    lines = tasks_content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        if 'return self.criterion(preds, batch)' in line and not found:
            context = '\n'.join(lines[max(0, i-30):i])
            
            if 'def loss(self, batch, preds=None):' in context and 'class DetectionModel' in tasks_content[:tasks_content.find('\n'.join(lines[:i]))]:
                found = True
                new_lines.pop()
                
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# EdgeAware: Filter dual-head outputs')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # Use only Detect head')
                new_lines.append('')
                new_lines.append(line)
                print("✅ 已添加双检测头过滤")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
else:
    print("✅ tasks.py已包含双检测头过滤")

# 步骤6: 清理cache
print("\n🗑️  步骤6: 清理cache...")
for cache in ['/root/autodl-tmp/calibration_dataset/train/labels.cache',
              '/root/autodl-tmp/calibration_dataset/valid/labels.cache']:
    if Path(cache).exists():
        Path(cache).unlink()
        print(f"  ✅ {cache}")

# 步骤7: 创建训练脚本
print("\n📝 步骤7: 创建训练脚本...")

# 简单测试脚本
with open(main_dir / 'test_import.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
print("测试导入...")
try:
    from ultralytics import YOLO
    print("✅ 导入成功")
    
    # 测试EdgeAware模块
    from ultralytics.nn.modules import OptimizedGSCNN_edge, FTInfer, FourierFittingLayer, EdgeFusion
    print("✅ EdgeAware模块导入成功")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
''')

# YOLOv8n测试
with open(main_dir / 'test_yolov8n_quick.py', 'w') as f:
    f.write('''from ultralytics import YOLO
model = YOLO('yolov8n.yaml')
model.train(data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
            epochs=5, batch=4, device=0, name='test')
''')

# EdgeAware训练
with open(main_dir / 'train_edgeaware_quick.py', 'w') as f:
    f.write('''from ultralytics import YOLO
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
model.train(data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
            epochs=20, batch=4, device=0, name='edgeaware')
''')

for script in ['test_import.py', 'test_yolov8n_quick.py', 'train_edgeaware_quick.py']:
    os.chmod(main_dir / script, 0o755)

print("  ✅ test_import.py")
print("  ✅ test_yolov8n_quick.py")
print("  ✅ train_edgeaware_quick.py")

# 完成
print("\n" + "=" * 80)
print("✅ 激进修复完成！")
print("=" * 80)

print("\n替换内容:")
print("  1. ✅ ultralytics/utils/ → 官方版本")
print("  2. ✅ ultralytics/nn/modules/ → 官方版本")
print("  3. ✅ EdgeAware自定义模块 → 已恢复")
print("  4. ✅ __init__.py → 已注册EdgeAware模块")
print("  5. ✅ tasks.py → 已添加双检测头过滤")

print("\n测试步骤:")
print("  1. python test_import.py")
print("  2. python test_yolov8n_quick.py")
print("  3. python train_edgeaware_quick.py")

print("\n" + "=" * 80)

