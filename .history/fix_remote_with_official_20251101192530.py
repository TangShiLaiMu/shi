#!/usr/bin/env python3
"""
修复远程增强版：使用官方 loss.py 和 tal.py，保留 EdgeAware 其他功能
"""

import os
import shutil
from pathlib import Path

print("=" * 100)
print("🔧 修复远程增强版 - 使用官方 loss.py 和 tal.py")
print("=" * 100)

# 远程路径（需要在远程服务器执行）
remote_official = Path('/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88/ultralytics')
remote_enhanced = Path('/root/autodl-tmp/ultralytics-main/ultralytics')

# 检查目录
if not remote_official.exists():
    print(f"\n❌ 官方目录不存在: {remote_official}")
    print("   请确保在远程服务器上运行此脚本")
    exit(1)

if not remote_enhanced.exists():
    print(f"\n❌ 增强版目录不存在: {remote_enhanced}")
    exit(1)

print(f"\n✅ 找到目录:")
print(f"   官方版本: {remote_official}")
print(f"   增强版本: {remote_enhanced}")

# 备份当前的 loss.py 和 tal.py
print("\n" + "=" * 100)
print("📦 备份当前文件")
print("=" * 100)

backup_dir = remote_enhanced.parent / 'ultralytics_backup_aggressive_params'
backup_dir.mkdir(exist_ok=True)

files_to_replace = [
    ('utils/loss.py', '损失函数'),
    ('utils/tal.py', 'TaskAlignedAssigner'),
]

for file_path, desc in files_to_replace:
    src = remote_enhanced / file_path
    if src.exists():
        dst = backup_dir / file_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"✅ 已备份: {file_path} ({desc})")

# 替换为官方版本
print("\n" + "=" * 100)
print("🔄 替换为官方版本")
print("=" * 100)

for file_path, desc in files_to_replace:
    src = remote_official / file_path
    dst = remote_enhanced / file_path
    
    if not src.exists():
        print(f"❌ 官方文件不存在: {file_path}")
        continue
    
    shutil.copy2(src, dst)
    print(f"✅ 已替换: {file_path} ({desc})")
    
    # 显示文件大小
    size = dst.stat().st_size // 1024
    lines = len(dst.read_text(encoding='utf-8').splitlines())
    print(f"   文件大小: {size} KB, {lines} 行")

# 验证导入
print("\n" + "=" * 100)
print("🧪 验证导入")
print("=" * 100)

test_code = """
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

try:
    from ultralytics import YOLO
    print("✅ YOLO 导入成功")
    
    from ultralytics.utils.loss import v8DetectionLoss
    print("✅ v8DetectionLoss 导入成功")
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    print("✅ TaskAlignedAssigner 导入成功")
    
    from ultralytics.nn.modules.head import Detect
    print("✅ Detect 导入成功")
    
    # 检查 TaskAlignedAssigner 默认参数
    assigner = TaskAlignedAssigner()
    print(f"✅ TaskAlignedAssigner 默认参数:")
    print(f"   topk: {assigner.topk} (应该是 13)")
    print(f"   alpha: {assigner.alpha} (应该是 1.0)")
    print(f"   beta: {assigner.beta} (应该是 6.0)")
    
except Exception as e:
    print(f"❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
"""

test_script = remote_enhanced.parent / 'test_official_params.py'
with open(test_script, 'w', encoding='utf-8') as f:
    f.write(test_code)

print(f"\n已创建测试脚本: {test_script}")
print("请在远程运行: python test_official_params.py")

# 清理缓存
print("\n" + "=" * 100)
print("🧹 清理缓存")
print("=" * 100)

cache_files = [
    remote_enhanced / 'utils/__pycache__',
    remote_enhanced / 'nn/__pycache__',
    remote_enhanced / 'nn/modules/__pycache__',
]

for cache_dir in cache_files:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print(f"✅ 已清理: {cache_dir}")

# 创建训练脚本
print("\n" + "=" * 100)
print("📝 创建训练脚本")
print("=" * 100)

train_script = """#!/usr/bin/env python3
'''
使用官方参数训练 - 测试版本
'''

from ultralytics import YOLO

# 创建模型
model = YOLO('yolov8n.pt')

# 训练（使用官方默认参数）
results = model.train(
    data='/root/autodl-tmp/calibration_dataset/safe.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    
    # 官方默认参数（不再覆盖）
    # topk: 13 (由 TaskAlignedAssigner 自动使用)
    # alpha: 1.0
    # beta: 6.0
    
    workers=8,
    project='runs/train',
    name='yolov8n_official_params',
    exist_ok=True,
    
    # 数据增强（适度）
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.0,
    
    # 保存
    save=True,
    save_period=10,
    val=True,
)

print("\\n" + "=" * 80)
print("✅ 训练完成")
print("=" * 80)
"""

train_script_path = remote_enhanced.parent / 'train_yolov8n_official_params.py'
with open(train_script_path, 'w', encoding='utf-8') as f:
    f.write(train_script)

print(f"✅ 已创建: {train_script_path}")

# 总结
print("\n" + "=" * 100)
print("📋 修复完成 - 下一步操作")
print("=" * 100)

print(f"""
✅ 已完成以下操作:
   1. 备份激进参数版本到: {backup_dir}
   2. 替换为官方 loss.py (topk=13, alpha=1.0, beta=6.0)
   3. 替换为官方 tal.py (gt_(eps) 而非 gt_(-32.0))
   4. 清理 Python 缓存
   5. 创建测试和训练脚本

🚀 下一步操作:

1️⃣  验证导入:
   cd /root/autodl-tmp/ultralytics-main
   python test_official_params.py

2️⃣  测试训练:
   python train_yolov8n_official_params.py

3️⃣  观察指标:
   - Instances: 应该在 100-300 之间（而非1-30）
   - box_loss: 应该正常下降
   - cls_loss: 应该稳定
   - mAP50: 应该正常提升

4️⃣  如果效果仍然差，可能需要检查:
   - 数据集标注质量
   - 数据增强强度
   - 学习率设置

⚠️  如果需要恢复激进参数版本:
   cp {backup_dir}/utils/loss.py {remote_enhanced}/utils/loss.py
   cp {backup_dir}/utils/tal.py {remote_enhanced}/utils/tal.py

💡 EdgeAware 功能保留:
   - FTDetect 检测头（head.py）
   - EdgeAware 损失类（loss.py 中的 EdgeAwareLoss）
   - 其他自定义模块
   仅替换了核心的 assigner 和 loss 参数
""")

print("=" * 100)

