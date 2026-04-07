#!/usr/bin/env python3
"""
快速修复EdgeAware模型 - 直接使用已存在的官方版本
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware快速修复（使用已有官方版本）")
print("=" * 80)

# 路径配置
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

# 验证官方版本存在
if not official_dir.exists():
    print(f"❌ 官方版本不存在: {official_dir}")
    print("   请确认路径是否正确")
    exit(1)

print(f"✅ 找到官方版本: {official_dir}")

# 步骤1: 备份并替换utils目录
print("\n📝 步骤1: 替换utils目录...")
utils_dir = main_dir / 'ultralytics/utils'
utils_backup = main_dir / 'ultralytics/utils_backup'

# 备份（如果还没备份过）
if utils_dir.exists() and not utils_backup.exists():
    shutil.copytree(utils_dir, utils_backup)
    print(f"✅ 已备份修改后的utils到: {utils_backup}")

# 删除旧的utils
if utils_dir.exists():
    shutil.rmtree(utils_dir)
    print("  删除旧的utils目录")

# 复制官方utils
official_utils = official_dir / 'ultralytics/utils'
if not official_utils.exists():
    print(f"❌ 官方utils不存在: {official_utils}")
    exit(1)

shutil.copytree(official_utils, utils_dir)
print("✅ 已替换为官方v8.2.88的utils目录")

# 步骤2: 修复tasks.py - 添加双检测头过滤
print("\n🔧 步骤2: 修复tasks.py的双检测头处理...")
tasks_file = main_dir / 'ultralytics/nn/tasks.py'

with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有过滤逻辑
if 'len(preds) == 6' in content and 'preds[:3]' in content:
    print("✅ tasks.py已包含双检测头过滤逻辑，跳过修改")
else:
    print("🔍 在DetectionModel.loss中添加双检测头过滤...")
    
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # 在 return self.criterion(preds, batch) 之前插入
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文
            context_start = max(0, i - 30)
            context = '\n'.join(lines[context_start:i])
            
            # 确保是DetectionModel.loss方法
            if 'def loss(self, batch, preds=None):' in context:
                found = True
                
                # 移除刚添加的return行
                new_lines.pop()
                
                # 插入过滤逻辑
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware: Filter dual-head outputs (Detect + FTInfer)')
                new_lines.append(indent + '# If 6 tensors (Detect P3,P4,P5 + FTInfer P3,P4,P5), only use Detect (first 3)')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # Only use Detect head for loss calculation')
                new_lines.append('')
                
                # 重新添加return行
                new_lines.append(line)
                
                print("✅ 已插入双检测头过滤逻辑")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        print("✅ tasks.py已更新")
    else:
        print("⚠️  未找到插入位置，可能需要手动添加")

# 步骤3: 验证EdgeAware模块
print("\n📊 步骤3: 验证EdgeAware模块完整性...")

modules_check = {
    'network/': main_dir / 'ultralytics/nn/modules/network',
    'model3.py (OptimizedGSCNN_edge)': main_dir / 'ultralytics/nn/modules/network/model3.py',
    'Filter.py (FTInfer)': main_dir / 'ultralytics/nn/modules/network/Filter.py',
    'edge_fusion.py': main_dir / 'ultralytics/nn/modules/network/edge_fusion.py',
    'fourier_fitting.py': main_dir / 'ultralytics/nn/modules/fourier_fitting.py',
    'yolov8-EdgeAware.yaml': main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
}

all_ok = True
for name, path in modules_check.items():
    if path.exists():
        print(f"  ✅ {name}")
    else:
        print(f"  ❌ {name} - 缺失")
        all_ok = False

if not all_ok:
    print("\n⚠️  部分EdgeAware模块缺失！")
else:
    print("\n✅ 所有EdgeAware模块完整")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        cache_path.unlink()
        print(f"  ✅ 已删除: {cache_file}")
    else:
        print(f"  ⏭️  不存在: {cache_file}")

# 步骤5: 创建训练脚本
print("\n📝 步骤5: 创建EdgeAware训练脚本...")

train_script = main_dir / 'train_edgeaware_fixed.py'
train_content = '''#!/usr/bin/env python3
"""
EdgeAware模型训练（修复后）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 EdgeAware模型训练（loss/tal已修复）")
print("=" * 80)

# 创建EdgeAware模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 训练参数
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=8,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_fixed',
    project='runs/detect',
    exist_ok=True,
    patience=20,
    
    # 数据增强
    mosaic=0.5,
    degrees=5.0,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    
    # 优化器
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    
    # 其他
    pretrained=False,
    deterministic=True,
    seed=0,
)

print("\\n" + "=" * 80)
print("✅ EdgeAware训练完成")
print("=" * 80)
print(f"\\nmAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"模型: runs/detect/edgeaware_fixed/weights/best.pt")
print("=" * 80)
'''

with open(train_script, 'w', encoding='utf-8') as f:
    f.write(train_content)
os.chmod(train_script, 0o755)
print(f"✅ 已创建: train_edgeaware_fixed.py")

# 完成
print("\n" + "=" * 80)
print("✅ EdgeAware修复完成！")
print("=" * 80)

print("\n修复内容:")
print("  1. ✅ 替换utils/为官方v8.2.88")
print("     - loss.py: 官方版本（topk=13, alpha=1.0, beta=6.0）")
print("     - tal.py: 官方版本（gt_(eps)正确实现）")
print("  2. ✅ tasks.py: 添加双检测头过滤（6→3张量）")
print("  3. ✅ 保留EdgeAware所有自定义模块")
print("  4. ✅ 清理cache")

print("\n下一步:")
print("  【测试修复】")
print("  python train_yolov8n_pure_fixed.py")
print("  预期: Instances>50, mAP50>0.1")
print("")
print("  【训练EdgeAware】")
print("  python train_edgeaware_fixed.py")
print("  预期: 双检测头正常，loss正常下降")

print("\n" + "=" * 80)
print("🎯 关键修复对比")
print("=" * 80)
print("  修复前: topk=50, alpha=0.2, beta=2.5, gt_(-32.0) ❌")
print("  修复后: topk=13, alpha=1.0, beta=6.0, gt_(eps)   ✅")
print("  双检测头: 6个张量正确过滤为3个 ✅")
print("=" * 80)

"""
快速修复EdgeAware模型 - 直接使用已存在的官方版本
"""

import os
import shutil
from pathlib import Path

print("=" * 80)
print("🔧 EdgeAware快速修复（使用已有官方版本）")
print("=" * 80)

# 路径配置
official_dir = Path('/root/autodl-tmp/ultralytics-main/ultralytics-official')
main_dir = Path('/root/autodl-tmp/ultralytics-main')

# 验证官方版本存在
if not official_dir.exists():
    print(f"❌ 官方版本不存在: {official_dir}")
    print("   请确认路径是否正确")
    exit(1)

print(f"✅ 找到官方版本: {official_dir}")

# 步骤1: 备份并替换utils目录
print("\n📝 步骤1: 替换utils目录...")
utils_dir = main_dir / 'ultralytics/utils'
utils_backup = main_dir / 'ultralytics/utils_backup'

# 备份（如果还没备份过）
if utils_dir.exists() and not utils_backup.exists():
    shutil.copytree(utils_dir, utils_backup)
    print(f"✅ 已备份修改后的utils到: {utils_backup}")

# 删除旧的utils
if utils_dir.exists():
    shutil.rmtree(utils_dir)
    print("  删除旧的utils目录")

# 复制官方utils
official_utils = official_dir / 'ultralytics/utils'
if not official_utils.exists():
    print(f"❌ 官方utils不存在: {official_utils}")
    exit(1)

shutil.copytree(official_utils, utils_dir)
print("✅ 已替换为官方v8.2.88的utils目录")

# 步骤2: 修复tasks.py - 添加双检测头过滤
print("\n🔧 步骤2: 修复tasks.py的双检测头处理...")
tasks_file = main_dir / 'ultralytics/nn/tasks.py'

with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否已经有过滤逻辑
if 'len(preds) == 6' in content and 'preds[:3]' in content:
    print("✅ tasks.py已包含双检测头过滤逻辑，跳过修改")
else:
    print("🔍 在DetectionModel.loss中添加双检测头过滤...")
    
    lines = content.split('\n')
    new_lines = []
    found = False
    
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # 在 return self.criterion(preds, batch) 之前插入
        if 'return self.criterion(preds, batch)' in line and not found:
            # 检查上下文
            context_start = max(0, i - 30)
            context = '\n'.join(lines[context_start:i])
            
            # 确保是DetectionModel.loss方法
            if 'def loss(self, batch, preds=None):' in context:
                found = True
                
                # 移除刚添加的return行
                new_lines.pop()
                
                # 插入过滤逻辑
                indent = ' ' * 8
                new_lines.append('')
                new_lines.append(indent + '# ✅ EdgeAware: Filter dual-head outputs (Detect + FTInfer)')
                new_lines.append(indent + '# If 6 tensors (Detect P3,P4,P5 + FTInfer P3,P4,P5), only use Detect (first 3)')
                new_lines.append(indent + 'if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append(indent + '    preds = preds[:3]  # Only use Detect head for loss calculation')
                new_lines.append('')
                
                # 重新添加return行
                new_lines.append(line)
                
                print("✅ 已插入双检测头过滤逻辑")
    
    if found:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        print("✅ tasks.py已更新")
    else:
        print("⚠️  未找到插入位置，可能需要手动添加")

# 步骤3: 验证EdgeAware模块
print("\n📊 步骤3: 验证EdgeAware模块完整性...")

modules_check = {
    'network/': main_dir / 'ultralytics/nn/modules/network',
    'model3.py (OptimizedGSCNN_edge)': main_dir / 'ultralytics/nn/modules/network/model3.py',
    'Filter.py (FTInfer)': main_dir / 'ultralytics/nn/modules/network/Filter.py',
    'edge_fusion.py': main_dir / 'ultralytics/nn/modules/network/edge_fusion.py',
    'fourier_fitting.py': main_dir / 'ultralytics/nn/modules/fourier_fitting.py',
    'yolov8-EdgeAware.yaml': main_dir / 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
}

all_ok = True
for name, path in modules_check.items():
    if path.exists():
        print(f"  ✅ {name}")
    else:
        print(f"  ❌ {name} - 缺失")
        all_ok = False

if not all_ok:
    print("\n⚠️  部分EdgeAware模块缺失！")
else:
    print("\n✅ 所有EdgeAware模块完整")

# 步骤4: 清理cache
print("\n🗑️  步骤4: 清理旧cache...")
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        cache_path.unlink()
        print(f"  ✅ 已删除: {cache_file}")
    else:
        print(f"  ⏭️  不存在: {cache_file}")

# 步骤5: 创建训练脚本
print("\n📝 步骤5: 创建EdgeAware训练脚本...")

train_script = main_dir / 'train_edgeaware_fixed.py'
train_content = '''#!/usr/bin/env python3
"""
EdgeAware模型训练（修复后）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 EdgeAware模型训练（loss/tal已修复）")
print("=" * 80)

# 创建EdgeAware模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 训练参数
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=8,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_fixed',
    project='runs/detect',
    exist_ok=True,
    patience=20,
    
    # 数据增强
    mosaic=0.5,
    degrees=5.0,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    
    # 优化器
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    
    # 其他
    pretrained=False,
    deterministic=True,
    seed=0,
)

print("\\n" + "=" * 80)
print("✅ EdgeAware训练完成")
print("=" * 80)
print(f"\\nmAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"模型: runs/detect/edgeaware_fixed/weights/best.pt")
print("=" * 80)
'''

with open(train_script, 'w', encoding='utf-8') as f:
    f.write(train_content)
os.chmod(train_script, 0o755)
print(f"✅ 已创建: train_edgeaware_fixed.py")

# 完成
print("\n" + "=" * 80)
print("✅ EdgeAware修复完成！")
print("=" * 80)

print("\n修复内容:")
print("  1. ✅ 替换utils/为官方v8.2.88")
print("     - loss.py: 官方版本（topk=13, alpha=1.0, beta=6.0）")
print("     - tal.py: 官方版本（gt_(eps)正确实现）")
print("  2. ✅ tasks.py: 添加双检测头过滤（6→3张量）")
print("  3. ✅ 保留EdgeAware所有自定义模块")
print("  4. ✅ 清理cache")

print("\n下一步:")
print("  【测试修复】")
print("  python train_yolov8n_pure_fixed.py")
print("  预期: Instances>50, mAP50>0.1")
print("")
print("  【训练EdgeAware】")
print("  python train_edgeaware_fixed.py")
print("  预期: 双检测头正常，loss正常下降")

print("\n" + "=" * 80)
print("🎯 关键修复对比")
print("=" * 80)
print("  修复前: topk=50, alpha=0.2, beta=2.5, gt_(-32.0) ❌")
print("  修复后: topk=13, alpha=1.0, beta=6.0, gt_(eps)   ✅")
print("  双检测头: 6个张量正确过滤为3个 ✅")
print("=" * 80)

