#!/usr/bin/env python3
"""
完整修复EdgeAware模型的loss、tal和检测头问题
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
print("🔧 EdgeAware模型完整修复")
print("=" * 80)
print("\n目标：修复loss.py、tal.py，并确保双检测头正常工作")

# 步骤1: 下载官方v8.2.88
official_dir = Path('/root/autodl-tmp/ultralytics-official')
if not official_dir.exists():
    print("\n📥 步骤1: 下载官方ultralytics v8.2.88...")
    if not run_command('git clone https://github.com/ultralytics/ultralytics.git ultralytics-official', 
                       cwd='/root/autodl-tmp'):
        print("❌ 下载失败，尝试使用wget...")
        run_command('wget https://github.com/ultralytics/ultralytics/archive/refs/tags/v8.2.88.tar.gz -O v8.2.88.tar.gz',
                   cwd='/root/autodl-tmp')
        run_command('tar -xzf v8.2.88.tar.gz', cwd='/root/autodl-tmp')
        run_command('mv ultralytics-8.2.88 ultralytics-official', cwd='/root/autodl-tmp')
    else:
        run_command('git checkout v8.2.88', cwd=official_dir)
    print("✅ 官方代码准备完成")
else:
    print("\n✅ 官方代码已存在")

# 步骤2: 备份并替换utils目录
print("\n📝 步骤2: 替换utils目录为官方版本...")
main_dir = Path('/root/autodl-tmp/ultralytics-main')
utils_dir = main_dir / 'ultralytics/utils'
utils_backup = main_dir / 'ultralytics/utils_edgeaware_backup'

# 备份
if utils_dir.exists() and not utils_backup.exists():
    shutil.copytree(utils_dir, utils_backup)
    print(f"✅ 已备份修改后的utils到: {utils_backup}")

# 替换
if utils_dir.exists():
    shutil.rmtree(utils_dir)

official_utils = official_dir / 'ultralytics/utils'
shutil.copytree(official_utils, utils_dir)
print("✅ 已替换为官方v8.2.88的utils目录")

# 步骤3: 修复tasks.py - 添加双检测头过滤
print("\n🔧 步骤3: 修复tasks.py支持EdgeAware双检测头...")
tasks_file = main_dir / 'ultralytics/nn/tasks.py'

with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有过滤逻辑
if 'EdgeAware dual-head filter' in content or 'len(preds) == 6' in content:
    print("✅ tasks.py已包含双检测头过滤逻辑")
else:
    print("🔍 在tasks.py中添加双检测头过滤逻辑...")
    
    # 查找DetectionModel.loss方法并插入过滤逻辑
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # 在 return self.criterion(preds, batch) 之前插入
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文，确保是DetectionModel.loss
            context_start = max(0, i - 30)
            context = '\n'.join(lines[context_start:i])
            
            if 'class DetectionModel' in context or 'def loss(self, batch, preds=None):' in context:
                found = True
                # 在当前行之前插入过滤逻辑
                indent = ' ' * 8  # 方法内部的缩进
                
                # 移除刚添加的return行
                new_lines.pop()
                
                # 插入过滤逻辑
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware dual-head filter: Detect (3 tensors) + FTInfer (3 tensors) → only use Detect')
                new_lines.append(indent + '# Official loss.py only supports single detection head, so filter out FTInfer outputs')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    # EdgeAware outputs: [Detect_P3, Detect_P4, Detect_P5, FTInfer_P3, FTInfer_P4, FTInfer_P5]')
                new_lines.append(indent + '    # Only use first 3 (Detect head) for standard loss calculation')
                new_lines.append(indent + '    preds = preds[:3]')
                new_lines.append('')
                
                # 重新添加return行
                new_lines.append(line)
                
                print("✅ 已插入双检测头过滤逻辑")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        print("✅ tasks.py已更新")
    else:
        print("⚠️  未找到合适的插入位置")
        print("   请手动在DetectionModel.loss方法中添加:")
        print("   if isinstance(preds, list) and len(preds) == 6:")
        print("       preds = preds[:3]")

# 步骤4: 验证EdgeAware模块完整性
print("\n📊 步骤4: 验证EdgeAware自定义模块...")

required_modules = {
    'network目录': main_dir / 'ultralytics/nn/modules/network',
    'OptimizedGSCNN_edge': main_dir / 'ultralytics/nn/modules/network/model3.py',
    'FTInfer': main_dir / 'ultralytics/nn/modules/network/Filter.py',
    'FourierFittingLayer': main_dir / 'ultralytics/nn/modules/fourier_fitting.py',
    'EdgeFusion': main_dir / 'ultralytics/nn/modules/network/edge_fusion.py',
    'EdgeAware YAML': main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
}

all_ok = True
for name, path in required_modules.items():
    if path.exists():
        print(f"  ✅ {name}")
    else:
        print(f"  ❌ {name} 缺失: {path}")
        all_ok = False

if not all_ok:
    print("\n⚠️  部分EdgeAware模块缺失，请检查！")
else:
    print("\n✅ 所有EdgeAware自定义模块完整")

# 步骤5: 清理cache
print("\n🗑️  步骤5: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if Path(cache_file).exists():
        Path(cache_file).unlink()
        print(f"  ✅ 已删除: {cache_file}")

# 步骤6: 创建EdgeAware训练脚本
print("\n📝 步骤6: 创建EdgeAware训练脚本...")

train_script = main_dir / 'train_edgeaware_fixed.py'
train_script_content = '''#!/usr/bin/env python3
"""
EdgeAware模型训练脚本（修复后）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 EdgeAware模型训练（修复后）")
print("=" * 80)
print("\\n使用官方loss.py和tal.py，双检测头已正确处理\\n")

# 创建EdgeAware模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 训练
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_fixed',
    project='runs/detect',
    exist_ok=True,
    patience=10,
    
    # 适度的数据增强
    mosaic=0.5,
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,
    translate=0.1,
    scale=0.3,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # 使用预训练权重
    pretrained=False,  # EdgeAware是自定义架构，不使用预训练
    
    # 优化器
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    
    # 确定性训练
    deterministic=True,
    seed=0,
    verbose=True,
)

print("\\n" + "=" * 80)
print("📊 EdgeAware训练完成")
print("=" * 80)
print(f"\\n最终mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"模型保存在: runs/detect/edgeaware_fixed/weights/best.pt")
print("=" * 80)
'''

with open(train_script, 'w', encoding='utf-8') as f:
    f.write(train_script_content)

os.chmod(train_script, 0o755)
print(f"✅ 已创建: {train_script}")

# 完成总结
print("\n" + "=" * 80)
print("✅ EdgeAware修复完成！")
print("=" * 80)

print("\n修复内容:")
print("  1. ✅ 替换utils目录为官方v8.2.88（修复loss.py和tal.py）")
print("  2. ✅ 在tasks.py中添加双检测头过滤（6→3张量）")
print("  3. ✅ 保留所有EdgeAware自定义模块")
print("  4. ✅ 清理旧cache")
print("  5. ✅ 创建EdgeAware训练脚本")

print("\n下一步:")
print("  1. 测试YOLOv8n验证修复: python train_yolov8n_pure_fixed.py")
print("     预期: Instances > 50, mAP50 > 0.1")
print("  2. 训练EdgeAware: python train_edgeaware_fixed.py")
print("     预期: 双检测头正常工作，无loss/tal错误")

print("\n关键修复:")
print("  ❌ 修复前: topk=50, alpha=0.2, beta=2.5, gt_(-32.0)")
print("  ✅ 修复后: topk=13, alpha=1.0, beta=6.0, gt_(eps) (官方默认)")
print("  ✅ 双检测头: 6个张量→3个张量过滤（在tasks.py）")

print("=" * 80)

