#!/usr/bin/env python3
"""
🎯 YOLOv8n + 宽松Assigner
   - 不加载FT标签（使用safe_vanilla.yaml）
   - 使用优化的Assigner参数（topk=50, alpha=0.2, beta=2.5）
   - 完全禁用数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🎯 YOLOv8n + 宽松Assigner测试")
print("   - 不加载FT标签")
print("   - topk=50, alpha=0.2, beta=2.5")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def relaxed_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用宽松Assigner参数"""
    # 调用原始__init__
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    # 🔧 应用宽松Assigner参数
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔄 应用宽松Assigner参数:")
    print(f"  topk=50 (更多候选)")
    print(f"  alpha=0.2 (更关注IoU)")
    print(f"  beta=2.5 (降低分类要求)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = relaxed_v8loss_init

print("✅ 宽松Assigner参数已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('yolov8n.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # ✅ 不加载FT
    epochs=20,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='yolov8n_relaxed',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 完全禁用数据增强
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print("=" * 80)


"""
🎯 YOLOv8n + 宽松Assigner
   - 不加载FT标签（使用safe_vanilla.yaml）
   - 使用优化的Assigner参数（topk=50, alpha=0.2, beta=2.5）
   - 完全禁用数据增强
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🎯 YOLOv8n + 宽松Assigner测试")
print("   - 不加载FT标签")
print("   - topk=50, alpha=0.2, beta=2.5")
print("=" * 80)

# ==================== 应用宽松Assigner参数 ====================
from ultralytics.utils import loss

original_v8loss_init = loss.v8DetectionLoss.__init__

def relaxed_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 使用宽松Assigner参数"""
    # 调用原始__init__
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    # 🔧 应用宽松Assigner参数
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)
    
    print("=" * 80)
    print("🔄 应用宽松Assigner参数:")
    print(f"  topk=50 (更多候选)")
    print(f"  alpha=0.2 (更关注IoU)")
    print(f"  beta=2.5 (降低分类要求)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = relaxed_v8loss_init

print("✅ 宽松Assigner参数已应用")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

model = YOLO('yolov8n.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # ✅ 不加载FT
    epochs=20,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='yolov8n_relaxed',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 完全禁用数据增强
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,
    
    # 其他参数
    patience=50,
    save=True,
    val=True,
    plots=True,
    cache=False,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ 训练完成")
print("=" * 80)

