#!/usr/bin/env python3
"""
最终修复：完整备份所有EdgeAware依赖
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware最终修复（完整备份）")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"❌ 官方版本不存在: {official_dir}")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# 步骤1: 备份EdgeAware所有自定义文件
print("\n📦 步骤1: 备份EdgeAware所有自定义文件...")

backup_dir = main_dir / 'edgeaware_backup_complete'
if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

# 完整的EdgeAware模块列表
edgeaware_modules = [
    # network子模块（目录）
    'ultralytics/nn/modules/network',
    # nn/modules根目录的自定义文件
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/nn/modules/model.py',  # ✅ 关键：GSCNN组件
    # 模型配置
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

for module_path in edgeaware_modules:
    source = main_dir / module_path
    if source.exists():
        dest = backup_dir / module_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
            print(f"  ✅ 已备份目录: {module_path}")
        else:
            shutil.copy2(source, dest)
            print(f"  ✅ 已备份文件: {module_path}")
    else:
        print(f"  ⚠️  不存在（跳过）: {module_path}")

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
        print(f"  🗑️  已删除旧版本: {dir_path}")
    
    # 复制官方版本
    shutil.copytree(source, target)
    print(f"  ✅ 已替换为官方版本: {dir_path}")

# 步骤3: 恢复EdgeAware模块
print("\n📦 步骤3: 恢复EdgeAware自定义模块...")

for module_path in edgeaware_modules:
    source = backup_dir / module_path
    target = main_dir / module_path
    
    if not source.exists():
        print(f"  ⚠️  备份不存在（跳过）: {module_path}")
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
        print(f"  ✅ 已恢复目录: {module_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 已恢复文件: {module_path}")

# 步骤4: 更新__init__.py注册EdgeAware模块
print("\n🔧 步骤4: 注册EdgeAware模块...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 需要添加的导入（按正确顺序）
imports_to_add = [
    ('from .model import RegularStream, ShapeStream, FeatureFusion, GRAD', 'model components'),
    ('from .network.model3 import OptimizedGSCNN_edge', 'EdgeAware backbone'),
    ('from .network.edge_fusion import EdgeFusion', 'edge fusion'),
    ('from .network.Filter import FTInfer', 'FT inference head'),
    ('from .fourier_fitting import FourierFittingLayer', 'Fourier fitting'),
]

modules_to_add = [
    'RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
    'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer'
]

# 添加导入
for import_line, description in imports_to_add:
    if import_line not in content:
        # 在from .block import之后添加
        if 'from .block import' in content:
            content = content.replace(
                'from .block import',
                import_line + '\nfrom .block import',
                1
            )
            print(f"  ✅ 已添加: {description}")
        else:
            # 如果找不到.block，在__all__之前添加
            content = content.replace(
                '__all__ = (',
                import_line + '\n\n__all__ = (',
                1
            )
            print(f"  ✅ 已添加（fallback）: {description}")

# 添加到__all__
if '__all__ = (' in content:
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

# 步骤5: 修复tasks.py的双检测头过滤
print("\n🔧 步骤5: 修复tasks.py...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

# 检查是否已经有双检测头过滤
if 'len(preds) == 6' not in tasks_content:
    lines = tasks_content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # 在DetectionModel.loss的return语句前添加
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文，确保在DetectionModel.loss中
            context = '\n'.join(lines[max(0, i-30):i])
            
            if 'def loss(self, batch, preds=None):' in context:
                found = True
                new_lines.pop()  # 移除刚添加的return行
                
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware: Filter dual-head outputs')
                new_lines.append(indent + '# If preds contains 6 tensors (Detect 3 + FTInfer 3), use only Detect head')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # Use only Detect head (P3, P4, P5)')
                new_lines.append('')
                new_lines.append(line)  # 重新添加return行
                print("  ✅ 已添加双检测头过滤逻辑")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
    else:
        print("  ⚠️  未找到合适的插入位置，请手动检查")
else:
    print("  ✅ tasks.py已包含双检测头过滤")

# 步骤6: 清理cache
print("\n🗑️  步骤6: 清理cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    if Path(cache).exists():
        Path(cache).unlink()
        print(f"  ✅ 已删除: {cache}")
    else:
        print(f"  ⚠️  不存在: {cache}")

# 步骤7: 创建测试脚本
print("\n📝 步骤7: 创建测试脚本...")

# 简单测试脚本
with open(main_dir / 'test_import.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
"""测试所有导入"""
print("=" * 60)
print("测试导入...")
print("=" * 60)

try:
    print("\\n1️⃣  导入YOLO...")
    from ultralytics import YOLO
    print("   ✅ YOLO导入成功")
    
    print("\\n2️⃣  导入EdgeAware基础组件...")
    from ultralytics.nn.modules import RegularStream, ShapeStream, FeatureFusion, GRAD
    print("   ✅ GSCNN组件导入成功")
    
    print("\\n3️⃣  导入EdgeAware模块...")
    from ultralytics.nn.modules import OptimizedGSCNN_edge, FTInfer, FourierFittingLayer, EdgeFusion
    print("   ✅ EdgeAware模块导入成功")
    
    print("\\n4️⃣  加载YOLOv8n配置...")
    model = YOLO('yolov8n.yaml')
    print("   ✅ YOLOv8n配置加载成功")
    
    print("\\n5️⃣  加载EdgeAware配置...")
    model_ea = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    print("   ✅ EdgeAware配置加载成功")
    
    print("\\n" + "=" * 60)
    print("✅ 所有测试通过！")
    print("=" * 60)
    
except Exception as e:
    print(f"\\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()
    print("\\n" + "=" * 60)
    print("❌ 测试失败")
    print("=" * 60)
''')

# YOLOv8n快速训练
with open(main_dir / 'train_yolov8n_baseline.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
from ultralytics import YOLO

print("训练YOLOv8n baseline...")
model = YOLO('yolov8n.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10,
    batch=4,
    device=0,
    imgsz=640,
    workers=4,
    name='yolov8n_baseline',
    project='runs/detect'
)
''')

# EdgeAware训练
with open(main_dir / 'train_edgeaware_final.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
from ultralytics import YOLO

print("训练EdgeAware模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    device=0,
    imgsz=640,
    workers=4,
    name='edgeaware_final',
    project='runs/detect'
)
''')

for script in ['test_import.py', 'train_yolov8n_baseline.py', 'train_edgeaware_final.py']:
    os.chmod(main_dir / script, 0o755)

print("  ✅ test_import.py")
print("  ✅ train_yolov8n_baseline.py")
print("  ✅ train_edgeaware_final.py")

# 完成
print("\n" + "=" * 80)
print("✅ 最终修复完成！")
print("=" * 80)

print("\n📦 已备份并恢复:")
print("  1. ✅ ultralytics/nn/modules/network/ (EdgeAware网络)")
print("  2. ✅ ultralytics/nn/modules/fourier_fitting.py")
print("  3. ✅ ultralytics/nn/modules/model.py (GSCNN组件)")
print("  4. ✅ ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")

print("\n🔄 已替换为官方版本:")
print("  1. ✅ ultralytics/utils/ → v8.2.88")
print("  2. ✅ ultralytics/nn/modules/ → v8.2.88 (已恢复EdgeAware)")

print("\n🔧 已修改:")
print("  1. ✅ __init__.py → 注册EdgeAware模块")
print("  2. ✅ tasks.py → 双检测头过滤")

print("\n🧪 测试步骤:")
print("  1. python test_import.py           # 测试导入")
print("  2. python train_yolov8n_baseline.py  # 测试baseline")
print("  3. python train_edgeaware_final.py   # 训练EdgeAware")

print("\n" + "=" * 80)

"""
最终修复：完整备份所有EdgeAware依赖
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware最终修复（完整备份）")
print("=" * 80)

# 路径
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

if not official_dir.exists():
    print(f"❌ 官方版本不存在: {official_dir}")
    exit(1)

print(f"✅ 使用官方版本: {official_dir}")

# 步骤1: 备份EdgeAware所有自定义文件
print("\n📦 步骤1: 备份EdgeAware所有自定义文件...")

backup_dir = main_dir / 'edgeaware_backup_complete'
if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir()

# 完整的EdgeAware模块列表
edgeaware_modules = [
    # network子模块（目录）
    'ultralytics/nn/modules/network',
    # nn/modules根目录的自定义文件
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/nn/modules/model.py',  # ✅ 关键：GSCNN组件
    # 模型配置
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

for module_path in edgeaware_modules:
    source = main_dir / module_path
    if source.exists():
        dest = backup_dir / module_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
            print(f"  ✅ 已备份目录: {module_path}")
        else:
            shutil.copy2(source, dest)
            print(f"  ✅ 已备份文件: {module_path}")
    else:
        print(f"  ⚠️  不存在（跳过）: {module_path}")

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
        print(f"  🗑️  已删除旧版本: {dir_path}")
    
    # 复制官方版本
    shutil.copytree(source, target)
    print(f"  ✅ 已替换为官方版本: {dir_path}")

# 步骤3: 恢复EdgeAware模块
print("\n📦 步骤3: 恢复EdgeAware自定义模块...")

for module_path in edgeaware_modules:
    source = backup_dir / module_path
    target = main_dir / module_path
    
    if not source.exists():
        print(f"  ⚠️  备份不存在（跳过）: {module_path}")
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
        print(f"  ✅ 已恢复目录: {module_path}")
    else:
        shutil.copy2(source, target)
        print(f"  ✅ 已恢复文件: {module_path}")

# 步骤4: 更新__init__.py注册EdgeAware模块
print("\n🔧 步骤4: 注册EdgeAware模块...")

init_file = main_dir / 'ultralytics/nn/modules/__init__.py'
with open(init_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 需要添加的导入（按正确顺序）
imports_to_add = [
    ('from .model import RegularStream, ShapeStream, FeatureFusion, GRAD', 'model components'),
    ('from .network.model3 import OptimizedGSCNN_edge', 'EdgeAware backbone'),
    ('from .network.edge_fusion import EdgeFusion', 'edge fusion'),
    ('from .network.Filter import FTInfer', 'FT inference head'),
    ('from .fourier_fitting import FourierFittingLayer', 'Fourier fitting'),
]

modules_to_add = [
    'RegularStream', 'ShapeStream', 'FeatureFusion', 'GRAD',
    'OptimizedGSCNN_edge', 'EdgeFusion', 'FTInfer', 'FourierFittingLayer'
]

# 添加导入
for import_line, description in imports_to_add:
    if import_line not in content:
        # 在from .block import之后添加
        if 'from .block import' in content:
            content = content.replace(
                'from .block import',
                import_line + '\nfrom .block import',
                1
            )
            print(f"  ✅ 已添加: {description}")
        else:
            # 如果找不到.block，在__all__之前添加
            content = content.replace(
                '__all__ = (',
                import_line + '\n\n__all__ = (',
                1
            )
            print(f"  ✅ 已添加（fallback）: {description}")

# 添加到__all__
if '__all__ = (' in content:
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

# 步骤5: 修复tasks.py的双检测头过滤
print("\n🔧 步骤5: 修复tasks.py...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    tasks_content = f.read()

# 检查是否已经有双检测头过滤
if 'len(preds) == 6' not in tasks_content:
    lines = tasks_content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # 在DetectionModel.loss的return语句前添加
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文，确保在DetectionModel.loss中
            context = '\n'.join(lines[max(0, i-30):i])
            
            if 'def loss(self, batch, preds=None):' in context:
                found = True
                new_lines.pop()  # 移除刚添加的return行
                
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware: Filter dual-head outputs')
                new_lines.append(indent + '# If preds contains 6 tensors (Detect 3 + FTInfer 3), use only Detect head')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # Use only Detect head (P3, P4, P5)')
                new_lines.append('')
                new_lines.append(line)  # 重新添加return行
                print("  ✅ 已添加双检测头过滤逻辑")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
    else:
        print("  ⚠️  未找到合适的插入位置，请手动检查")
else:
    print("  ✅ tasks.py已包含双检测头过滤")

# 步骤6: 清理cache
print("\n🗑️  步骤6: 清理cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache in cache_files:
    if Path(cache).exists():
        Path(cache).unlink()
        print(f"  ✅ 已删除: {cache}")
    else:
        print(f"  ⚠️  不存在: {cache}")

# 步骤7: 创建测试脚本
print("\n📝 步骤7: 创建测试脚本...")

# 简单测试脚本
with open(main_dir / 'test_import.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
"""测试所有导入"""
print("=" * 60)
print("测试导入...")
print("=" * 60)

try:
    print("\\n1️⃣  导入YOLO...")
    from ultralytics import YOLO
    print("   ✅ YOLO导入成功")
    
    print("\\n2️⃣  导入EdgeAware基础组件...")
    from ultralytics.nn.modules import RegularStream, ShapeStream, FeatureFusion, GRAD
    print("   ✅ GSCNN组件导入成功")
    
    print("\\n3️⃣  导入EdgeAware模块...")
    from ultralytics.nn.modules import OptimizedGSCNN_edge, FTInfer, FourierFittingLayer, EdgeFusion
    print("   ✅ EdgeAware模块导入成功")
    
    print("\\n4️⃣  加载YOLOv8n配置...")
    model = YOLO('yolov8n.yaml')
    print("   ✅ YOLOv8n配置加载成功")
    
    print("\\n5️⃣  加载EdgeAware配置...")
    model_ea = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    print("   ✅ EdgeAware配置加载成功")
    
    print("\\n" + "=" * 60)
    print("✅ 所有测试通过！")
    print("=" * 60)
    
except Exception as e:
    print(f"\\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()
    print("\\n" + "=" * 60)
    print("❌ 测试失败")
    print("=" * 60)
''')

# YOLOv8n快速训练
with open(main_dir / 'train_yolov8n_baseline.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
from ultralytics import YOLO

print("训练YOLOv8n baseline...")
model = YOLO('yolov8n.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10,
    batch=4,
    device=0,
    imgsz=640,
    workers=4,
    name='yolov8n_baseline',
    project='runs/detect'
)
''')

# EdgeAware训练
with open(main_dir / 'train_edgeaware_final.py', 'w') as f:
    f.write('''#!/usr/bin/env python3
from ultralytics import YOLO

print("训练EdgeAware模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    device=0,
    imgsz=640,
    workers=4,
    name='edgeaware_final',
    project='runs/detect'
)
''')

for script in ['test_import.py', 'train_yolov8n_baseline.py', 'train_edgeaware_final.py']:
    os.chmod(main_dir / script, 0o755)

print("  ✅ test_import.py")
print("  ✅ train_yolov8n_baseline.py")
print("  ✅ train_edgeaware_final.py")

# 完成
print("\n" + "=" * 80)
print("✅ 最终修复完成！")
print("=" * 80)

print("\n📦 已备份并恢复:")
print("  1. ✅ ultralytics/nn/modules/network/ (EdgeAware网络)")
print("  2. ✅ ultralytics/nn/modules/fourier_fitting.py")
print("  3. ✅ ultralytics/nn/modules/model.py (GSCNN组件)")
print("  4. ✅ ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")

print("\n🔄 已替换为官方版本:")
print("  1. ✅ ultralytics/utils/ → v8.2.88")
print("  2. ✅ ultralytics/nn/modules/ → v8.2.88 (已恢复EdgeAware)")

print("\n🔧 已修改:")
print("  1. ✅ __init__.py → 注册EdgeAware模块")
print("  2. ✅ tasks.py → 双检测头过滤")

print("\n🧪 测试步骤:")
print("  1. python test_import.py           # 测试导入")
print("  2. python train_yolov8n_baseline.py  # 测试baseline")
print("  3. python train_edgeaware_final.py   # 训练EdgeAware")

print("\n" + "=" * 80)

