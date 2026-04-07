#!/usr/bin/env python3
"""
自动化脚本：替换官方loss.py和tal.py，并修复双检测头支持
在远程服务器上运行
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
print("🔧 自动修复：替换官方loss.py和tal.py")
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

# 步骤2: 替换loss.py和tal.py
print("\n📝 步骤2: 替换loss.py和tal.py...")
main_dir = Path('/root/autodl-tmp/ultralytics-main')

# 备份
loss_file = main_dir / 'ultralytics/utils/loss.py'
tal_file = main_dir / 'ultralytics/utils/tal.py'

shutil.copy2(loss_file, str(loss_file) + '.modified_backup')
shutil.copy2(tal_file, str(tal_file) + '.modified_backup')
print("✅ 已备份修改后的文件")

# 替换
official_loss = official_dir / 'ultralytics/utils/loss.py'
official_tal = official_dir / 'ultralytics/utils/tal.py'

shutil.copy2(official_loss, loss_file)
shutil.copy2(official_tal, tal_file)
print("✅ 已替换为官方v8.2.88版本")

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
            
            if 'edge_bboxes = batch.get' in context and 'def loss(self, batch, preds=None):' in context:
                found = True
                # 插入过滤逻辑
                indent = ' ' * 8  # DetectionModel.loss方法的缩进
                new_lines.append('')
                new_lines.append(indent + '# ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append(indent + '# 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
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
        print("⚠️  未找到插入位置，请手动检查")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if Path(cache_file).exists():
        Path(cache_file).unlink()

print("✅ Cache已清理")

# 步骤5: 验证
print("\n" + "=" * 80)
print("📊 修复完成！")
print("=" * 80)

print("\n✅ 已替换为官方loss.py和tal.py")
print("✅ 已修复tasks.py支持双检测头")
print("✅ 已清理cache")

print("\nEdgeAware自定义模块检查:")
network_dir = main_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  ✅ network目录: {len(files)}个文件")
else:
    print(f"  ⚠️  network目录不存在")

fourier_file = main_dir / 'ultralytics/nn/modules/fourier_fitting.py'
print(f"  {'✅' if fourier_file.exists() else '⚠️ '} fourier_fitting.py")

filter_file = main_dir / 'ultralytics/nn/modules/network/Filter.py'
print(f"  {'✅' if filter_file.exists() else '⚠️ '} Filter.py (FTInfer)")

edgeaware_yaml = main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
print(f"  {'✅' if edgeaware_yaml.exists() else '⚠️ '} yolov8-EdgeAware.yaml")

print("\n下一步:")
print("  1. 测试YOLOv8n: python train_yolov8n_pure.py")
print("  2. 预期: Instances > 50, mAP50 > 0.1 (10 epochs)")
print("  3. 如果成功，训练EdgeAware: python train_edgeaware.py")
print("=" * 80)


"""
自动化脚本：替换官方loss.py和tal.py，并修复双检测头支持
在远程服务器上运行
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
print("🔧 自动修复：替换官方loss.py和tal.py")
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

# 步骤2: 替换loss.py和tal.py
print("\n📝 步骤2: 替换loss.py和tal.py...")
main_dir = Path('/root/autodl-tmp/ultralytics-main')

# 备份
loss_file = main_dir / 'ultralytics/utils/loss.py'
tal_file = main_dir / 'ultralytics/utils/tal.py'

shutil.copy2(loss_file, str(loss_file) + '.modified_backup')
shutil.copy2(tal_file, str(tal_file) + '.modified_backup')
print("✅ 已备份修改后的文件")

# 替换
official_loss = official_dir / 'ultralytics/utils/loss.py'
official_tal = official_dir / 'ultralytics/utils/tal.py'

shutil.copy2(official_loss, loss_file)
shutil.copy2(official_tal, tal_file)
print("✅ 已替换为官方v8.2.88版本")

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
            
            if 'edge_bboxes = batch.get' in context and 'def loss(self, batch, preds=None):' in context:
                found = True
                # 插入过滤逻辑
                indent = ' ' * 8  # DetectionModel.loss方法的缩进
                new_lines.append('')
                new_lines.append(indent + '# ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append(indent + '# 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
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
        print("⚠️  未找到插入位置，请手动检查")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if Path(cache_file).exists():
        Path(cache_file).unlink()

print("✅ Cache已清理")

# 步骤5: 验证
print("\n" + "=" * 80)
print("📊 修复完成！")
print("=" * 80)

print("\n✅ 已替换为官方loss.py和tal.py")
print("✅ 已修复tasks.py支持双检测头")
print("✅ 已清理cache")

print("\nEdgeAware自定义模块检查:")
network_dir = main_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  ✅ network目录: {len(files)}个文件")
else:
    print(f"  ⚠️  network目录不存在")

fourier_file = main_dir / 'ultralytics/nn/modules/fourier_fitting.py'
print(f"  {'✅' if fourier_file.exists() else '⚠️ '} fourier_fitting.py")

filter_file = main_dir / 'ultralytics/nn/modules/network/Filter.py'
print(f"  {'✅' if filter_file.exists() else '⚠️ '} Filter.py (FTInfer)")

edgeaware_yaml = main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
print(f"  {'✅' if edgeaware_yaml.exists() else '⚠️ '} yolov8-EdgeAware.yaml")

print("\n下一步:")
print("  1. 测试YOLOv8n: python train_yolov8n_pure.py")
print("  2. 预期: Instances > 50, mAP50 > 0.1 (10 epochs)")
print("  3. 如果成功，训练EdgeAware: python train_edgeaware.py")
print("=" * 80)

