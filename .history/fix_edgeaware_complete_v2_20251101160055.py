#!/usr/bin/env python3
"""
完整修复EdgeAware - 替换所有可能冲突的文件
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware完整修复v2（解决版本兼容问题）")
print("=" * 80)

# 路径配置
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"❌ 官方版本不存在: {official_dir}")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# 步骤1: 备份当前ultralytics目录（保留EdgeAware模块）
print("\n📦 步骤1: 备份EdgeAware自定义模块...")

backup_modules = {
    'network': main_dir / 'ultralytics/nn/modules/network',
    'fourier_fitting.py': main_dir / 'ultralytics/nn/modules/fourier_fitting.py',
    'EdgeAware.yaml': main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
}

backup_dir = main_dir / 'edgeaware_modules_backup'
if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

for name, path in backup_modules.items():
    if path.exists():
        dest = backup_dir / name
        if path.is_dir():
            shutil.copytree(path, dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        print(f"  ✅ 已备份: {name}")
    else:
        print(f"  ⚠️  不存在: {name}")

# 步骤2: 替换整个utils和相关模块
print("\n📝 步骤2: 替换utils和head.py...")

files_to_replace = [
    'ultralytics/utils',  # 整个目录
    'ultralytics/nn/modules/head.py',  # 单个文件
]

for rel_path in files_to_replace:
    source = official_dir / rel_path
    target = main_dir / rel_path
    
    if not source.exists():
        print(f"  ⚠️  官方文件不存在: {rel_path}")
        continue
    
    # 删除目标
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    
    # 复制
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    
    print(f"  ✅ 已替换: {rel_path}")

# 步骤3: 恢复EdgeAware模块
print("\n📦 步骤3: 恢复EdgeAware自定义模块...")

restore_modules = {
    'network': main_dir / 'ultralytics/nn/modules/network',
    'fourier_fitting.py': main_dir / 'ultralytics/nn/modules/fourier_fitting.py',
    'EdgeAware.yaml': main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
}

for name, target_path in restore_modules.items():
    source = backup_dir / name
    if source.exists():
        # 删除可能存在的目标
        if target_path.exists():
            if target_path.is_dir():
                shutil.rmtree(target_path)
            else:
                target_path.unlink()
        
        # 恢复
        if source.is_dir():
            shutil.copytree(source, target_path)
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target_path)
        print(f"  ✅ 已恢复: {name}")

# 步骤4: 修复__init__.py注册EdgeAware模块
print("\n🔧 步骤4: 确保EdgeAware模块已注册...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    init_content = f.read()

# 检查并添加EdgeAware模块导入
modules_to_import = [
    ('OptimizedGSCNN_edge', '.network.model3'),
    ('EdgeFusion', '.network.edge_fusion'),
    ('FTInfer', '.network.Filter'),
    ('FourierFittingLayer', '.fourier_fitting'),
]

modified = False
for module_name, import_path in modules_to_import:
    if f'from {import_path} import {module_name}' not in init_content:
        # 在imports部分添加
        import_line = f"from {import_path} import {module_name}\n"
        # 找到最后一个from .network import的位置
        if 'from .network' in init_content:
            lines = init_content.split('\n')
            insert_idx = -1
            for i, line in enumerate(lines):
                if 'from .network' in line or 'from .fourier' in line:
                    insert_idx = i
            if insert_idx >= 0:
                lines.insert(insert_idx + 1, import_line.strip())
                init_content = '\n'.join(lines)
                modified = True
                print(f"  ✅ 已添加导入: {module_name}")
    
    # 检查__all__
    if f'"{module_name}"' not in init_content and f"'{module_name}'" not in init_content:
        # 在__all__中添加
        if '__all__ = (' in init_content:
            init_content = init_content.replace('__all__ = (', f'__all__ = (\n    "{module_name}",')
            modified = True
            print(f"  ✅ 已添加到__all__: {module_name}")

if modified:
    with open(init_file, 'w', encoding='utf-8') as f:
        f.write(init_content)
    print("✅ __init__.py已更新")
else:
    print("✅ __init__.py无需修改")

# 步骤5: 修复tasks.py添加双检测头过滤
print("\n🔧 步骤5: 修复tasks.py双检测头处理...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

if 'len(preds) == 6' not in content or 'preds[:3]' not in content:
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        if 'return self.criterion(preds, batch)' in line and not found:
            context_start = max(0, i - 30)
            context = '\n'.join(lines[context_start:i])
            
            if 'def loss(self, batch, preds=None):' in context:
                found = True
                new_lines.pop()
                
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware: Filter dual-head (Detect + FTInfer)')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]')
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
        print(f"  ✅ 已删除: {cache}")

# 步骤7: 创建训练脚本
print("\n📝 步骤7: 创建训练脚本...")

# YOLOv8n测试脚本
test_script = main_dir / 'test_yolov8n.py'
with open(test_script, 'w') as f:
    f.write('''from ultralytics import YOLO
model = YOLO('yolov8n.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10, batch=4, imgsz=640, device=0,
    name='yolov8n_test', pretrained=True
)
''')
os.chmod(test_script, 0o755)

# EdgeAware训练脚本
edge_script = main_dir / 'train_edgeaware.py'
with open(edge_script, 'w') as f:
    f.write('''from ultralytics import YOLO
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50, batch=8, imgsz=640, device=0,
    name='edgeaware', pretrained=False,
    optimizer='AdamW', lr0=0.001
)
''')
os.chmod(edge_script, 0o755)

print("  ✅ test_yolov8n.py")
print("  ✅ train_edgeaware.py")

# 完成
print("\n" + "=" * 80)
print("✅ 完整修复完成！")
print("=" * 80)

print("\n修复内容:")
print("  1. ✅ 替换utils/为官方版本")
print("  2. ✅ 替换head.py为官方版本（解决TORCH_1_10错误）")
print("  3. ✅ 恢复EdgeAware所有自定义模块")
print("  4. ✅ 注册EdgeAware模块到__init__.py")
print("  5. ✅ tasks.py添加双检测头过滤")
print("  6. ✅ 清理cache")

print("\n下一步:")
print("  1. 测试导入: python -c 'from ultralytics import YOLO; print(\"OK\")'")
print("  2. 测试YOLOv8n: python test_yolov8n.py")
print("  3. 训练EdgeAware: python train_edgeaware.py")
print("=" * 80)

