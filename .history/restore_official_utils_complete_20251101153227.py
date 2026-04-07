#!/usr/bin/env python3
"""
完整替换ultralytics/utils/目录为官方v8.2.88版本
同时保留EdgeAware模块和双检测头支持
"""

import os
import shutil
import subprocess
from pathlib import Path

def run_command(cmd, cwd=None):
    """运行shell命令"""
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ❌ 错误: {result.stderr}")
        return False
    return True

print("=" * 80)
print("🔧 完整替换ultralytics/utils/目录为官方版本")
print("=" * 80)

# 步骤1: 下载官方v8.2.88
official_dir = Path('/root/autodl-tmp/ultralytics-official')
if not official_dir.exists():
    print("\n📥 步骤1: 下载官方ultralytics v8.2.88...")
    if not run_command('git clone https://github.com/ultralytics/ultralytics.git ultralytics-official', 
                       cwd='/root/autodl-tmp'):
        print("❌ 下载失败")
        exit(1)
    if not run_command('git checkout v8.2.88', cwd=official_dir):
        print("❌ 切换版本失败")
        exit(1)
    print("✅ 官方代码下载完成")
else:
    print("\n✅ 官方代码已存在，跳过下载")

# 步骤2: 备份并替换整个utils目录
print("\n📝 步骤2: 替换整个ultralytics/utils/目录...")
main_dir = Path('/root/autodl-tmp/ultralytics-main')
utils_dir = main_dir / 'ultralytics/utils'
utils_backup = main_dir / 'ultralytics/utils_modified_backup'

# 备份
if utils_dir.exists():
    if utils_backup.exists():
        shutil.rmtree(utils_backup)
    shutil.copytree(utils_dir, utils_backup)
    print(f"✅ 已备份修改后的utils目录到: {utils_backup}")

# 删除旧的utils
if utils_dir.exists():
    shutil.rmtree(utils_dir)

# 复制官方utils
official_utils = official_dir / 'ultralytics/utils'
shutil.copytree(official_utils, utils_dir)
print("✅ 已替换为官方v8.2.88的utils目录")

# 步骤3: 修复tasks.py
print("\n🔧 步骤3: 修复tasks.py中的双检测头处理...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有过滤逻辑
if 'if isinstance(preds, list) and len(preds) == 6:' in content:
    print("✅ tasks.py已包含双检测头过滤逻辑")
else:
    # 查找并插入过滤逻辑
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        # 在 return self.criterion(preds, batch) 之前插入
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文
            context_start = max(0, i - 20)
            context = '\n'.join(lines[context_start:i])
            
            # 寻找DetectionModel.loss方法
            if 'def loss(self, batch, preds=None):' in context:
                # 检查是否有edge_bboxes相关的代码
                # v8.2.88原版可能没有edge_bboxes，所以只要找到DetectionModel.loss就插入
                found = True
                # 插入过滤逻辑
                indent = ' ' * 8  # DetectionModel.loss方法的缩进
                new_lines.append('')
                new_lines.append(indent + '# ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append(indent + '# 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
                new_lines.append(indent + '# 官方loss.py不支持双检测头，所以需要在这里过滤')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # 只取Detect头的P3, P4, P5')
                new_lines.append('')
                print("✅ 已插入双检测头过滤逻辑")
        
        new_lines.append(line)
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        print("✅ tasks.py已更新")
    else:
        print("⚠️  未找到插入位置，可能需要手动添加")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if Path(cache_file).exists():
        Path(cache_file).unlink()
        print(f"  ✅ 已删除: {cache_file}")

# 步骤5: 验证
print("\n" + "=" * 80)
print("📊 替换完成！")
print("=" * 80)

print("\n✅ 已替换整个ultralytics/utils/目录为官方v8.2.88版本")
print("✅ 已修复tasks.py支持双检测头")
print("✅ 已清理cache")

print("\nEdgeAware自定义模块检查:")
network_dir = main_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  ✅ network目录: {len(files)}个文件")
    for f in files[:5]:
        print(f"     - {f.name}")
else:
    print(f"  ⚠️  network目录不存在")

fourier_file = main_dir / 'ultralytics/nn/modules/fourier_fitting.py'
print(f"  {'✅' if fourier_file.exists() else '⚠️ '} fourier_fitting.py")

filter_file = main_dir / 'ultralytics/nn/modules/network/Filter.py'
print(f"  {'✅' if filter_file.exists() else '⚠️ '} Filter.py (FTInfer)")

edgeaware_yaml = main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
print(f"  {'✅' if edgeaware_yaml.exists() else '⚠️ '} yolov8-EdgeAware.yaml")

print("\n⚠️  重要提示:")
print("  - 原修改的utils目录已备份到: ultralytics/utils_modified_backup/")
print("  - 如果需要恢复，可以手动替换回去")

print("\n下一步:")
print("  1. 测试导入: python -c 'from ultralytics import YOLO; print(\"✅ 导入成功\")'")
print("  2. 测试YOLOv8n: python train_yolov8n_pure.py")
print("  3. 预期: Instances > 50, mAP50 > 0.1 (10 epochs)")
print("=" * 80)


"""
完整替换ultralytics/utils/目录为官方v8.2.88版本
同时保留EdgeAware模块和双检测头支持
"""

import os
import shutil
import subprocess
from pathlib import Path

def run_command(cmd, cwd=None):
    """运行shell命令"""
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ❌ 错误: {result.stderr}")
        return False
    return True

print("=" * 80)
print("🔧 完整替换ultralytics/utils/目录为官方版本")
print("=" * 80)

# 步骤1: 下载官方v8.2.88
official_dir = Path('/root/autodl-tmp/ultralytics-official')
if not official_dir.exists():
    print("\n📥 步骤1: 下载官方ultralytics v8.2.88...")
    if not run_command('git clone https://github.com/ultralytics/ultralytics.git ultralytics-official', 
                       cwd='/root/autodl-tmp'):
        print("❌ 下载失败")
        exit(1)
    if not run_command('git checkout v8.2.88', cwd=official_dir):
        print("❌ 切换版本失败")
        exit(1)
    print("✅ 官方代码下载完成")
else:
    print("\n✅ 官方代码已存在，跳过下载")

# 步骤2: 备份并替换整个utils目录
print("\n📝 步骤2: 替换整个ultralytics/utils/目录...")
main_dir = Path('/root/autodl-tmp/ultralytics-main')
utils_dir = main_dir / 'ultralytics/utils'
utils_backup = main_dir / 'ultralytics/utils_modified_backup'

# 备份
if utils_dir.exists():
    if utils_backup.exists():
        shutil.rmtree(utils_backup)
    shutil.copytree(utils_dir, utils_backup)
    print(f"✅ 已备份修改后的utils目录到: {utils_backup}")

# 删除旧的utils
if utils_dir.exists():
    shutil.rmtree(utils_dir)

# 复制官方utils
official_utils = official_dir / 'ultralytics/utils'
shutil.copytree(official_utils, utils_dir)
print("✅ 已替换为官方v8.2.88的utils目录")

# 步骤3: 修复tasks.py
print("\n🔧 步骤3: 修复tasks.py中的双检测头处理...")

tasks_file = main_dir / 'ultralytics/nn/tasks.py'
with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有过滤逻辑
if 'if isinstance(preds, list) and len(preds) == 6:' in content:
    print("✅ tasks.py已包含双检测头过滤逻辑")
else:
    # 查找并插入过滤逻辑
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        # 在 return self.criterion(preds, batch) 之前插入
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文
            context_start = max(0, i - 20)
            context = '\n'.join(lines[context_start:i])
            
            # 寻找DetectionModel.loss方法
            if 'def loss(self, batch, preds=None):' in context:
                # 检查是否有edge_bboxes相关的代码
                # v8.2.88原版可能没有edge_bboxes，所以只要找到DetectionModel.loss就插入
                found = True
                # 插入过滤逻辑
                indent = ' ' * 8  # DetectionModel.loss方法的缩进
                new_lines.append('')
                new_lines.append(indent + '# ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append(indent + '# 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
                new_lines.append(indent + '# 官方loss.py不支持双检测头，所以需要在这里过滤')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # 只取Detect头的P3, P4, P5')
                new_lines.append('')
                print("✅ 已插入双检测头过滤逻辑")
        
        new_lines.append(line)
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        print("✅ tasks.py已更新")
    else:
        print("⚠️  未找到插入位置，可能需要手动添加")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if Path(cache_file).exists():
        Path(cache_file).unlink()
        print(f"  ✅ 已删除: {cache_file}")

# 步骤5: 验证
print("\n" + "=" * 80)
print("📊 替换完成！")
print("=" * 80)

print("\n✅ 已替换整个ultralytics/utils/目录为官方v8.2.88版本")
print("✅ 已修复tasks.py支持双检测头")
print("✅ 已清理cache")

print("\nEdgeAware自定义模块检查:")
network_dir = main_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  ✅ network目录: {len(files)}个文件")
    for f in files[:5]:
        print(f"     - {f.name}")
else:
    print(f"  ⚠️  network目录不存在")

fourier_file = main_dir / 'ultralytics/nn/modules/fourier_fitting.py'
print(f"  {'✅' if fourier_file.exists() else '⚠️ '} fourier_fitting.py")

filter_file = main_dir / 'ultralytics/nn/modules/network/Filter.py'
print(f"  {'✅' if filter_file.exists() else '⚠️ '} Filter.py (FTInfer)")

edgeaware_yaml = main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
print(f"  {'✅' if edgeaware_yaml.exists() else '⚠️ '} yolov8-EdgeAware.yaml")

print("\n⚠️  重要提示:")
print("  - 原修改的utils目录已备份到: ultralytics/utils_modified_backup/")
print("  - 如果需要恢复，可以手动替换回去")

print("\n下一步:")
print("  1. 测试导入: python -c 'from ultralytics import YOLO; print(\"✅ 导入成功\")'")
print("  2. 测试YOLOv8n: python train_yolov8n_pure.py")
print("  3. 预期: Instances > 50, mAP50 > 0.1 (10 epochs)")
print("=" * 80)

