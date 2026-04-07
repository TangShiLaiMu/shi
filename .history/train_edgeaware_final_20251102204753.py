#!/usr/bin/env python3
"""
🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)

🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)




🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)

🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)




🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)

🚀 EdgeAware最终训练版本
   - 使用safe_vanilla.yaml（不加载FT，避免干扰验证）
   - 使用宽松Assigner（topk=50, alpha=0.2, beta=2.5）
   - 适度数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🚀 EdgeAware最终训练")
print("   - 宽松Assigner（适配小目标）")
print("   - 不加载FT标签（稳定训练）")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def optimized_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用针对小目标优化的Assigner参数"""
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔧 小目标优化Assigner:")
    print(f"  topk=50 (5倍候选，更好覆盖小目标)")
    print(f"  alpha=0.2 (5倍IoU权重，关注定位)")
    print(f"  beta=2.5 (降低分类要求，适应训练初期)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = optimized_v8loss_init

print("✅ 小目标优化Assigner已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=50,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='edgeaware_final',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 适度数据增强（不完全禁用）
    mosaic=0.0,       # 小目标密集场景不适合mosaic
    mixup=0.0,
    copy_paste=0.0,
    degrees=5.0,      # 轻微旋转
    translate=0.05,   # 5%平移
    scale=0.1,        # 10%缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,       # 保留水平翻转
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
    close_mosaic=10,  # 最后10个epoch关闭mosaic
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print(f"📊 最佳权重: {results.save_dir}/weights/best.pt")
print("=" * 80)



