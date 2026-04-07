#!/usr/bin/env python3
"""
🧪 真正纯净的YOLOv8n测试
   - 使用safe_vanilla.yaml（无FT参数）
   - 回滚所有自定义修改
   - 验证数据集本身是否有问题
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("=" * 80)
print("🧪 真正纯净的YOLOv8n测试")
print("   - 不加载FT标签")
print("   - 使用YOLOv8原版参数")
print("=" * 80)

# ==================== 临时回滚所有修改 ====================
from ultralytics.utils import tal, loss

# 1. 回滚TaskAlignedAssigner.select_candidates_in_gts
original_select_candidates = tal.TaskAlignedAssigner.select_candidates_in_gts
def vanilla_select_candidates(xy_centers, gt_bboxes, eps=1e-9):
    """✅ YOLOv8原版：严格的GT内部判定"""
    import torch
    n_anchors = xy_centers.shape[0]
    bs, n_boxes, _ = gt_bboxes.shape
    lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
    bbox_deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2).view(bs, n_boxes, n_anchors, -1)
    # ✅ 使用原版的gt_(eps)，而不是我们修改的gt_(-32.0)
    return bbox_deltas.amin(3).gt_(eps)

tal.TaskAlignedAssigner.select_candidates_in_gts = staticmethod(vanilla_select_candidates)

# 2. 回滚v8DetectionLoss的Assigner参数
original_v8loss_init = loss.v8DetectionLoss.__init__

def vanilla_v8loss_init(self, model, tal_topk=13, detect_only=False):
    """✅ 强制使用YOLOv8原版Assigner参数"""
    # 调用原始__init__
    original_v8loss_init(self, model, tal_topk=tal_topk, detect_only=detect_only)
    
    # 🔧 强制重置Assigner参数为YOLOv8默认值
    from ultralytics.utils.tal import TaskAlignedAssigner
    self.assigner = TaskAlignedAssigner(topk=13, num_classes=self.nc, alpha=1.0, beta=6.0)
    
    print("=" * 80)
    print("🔄 回滚Assigner参数到YOLOv8默认值:")
    print(f"  topk=13 (原始默认)")
    print(f"  alpha=1.0 (原始默认)")
    print(f"  beta=6.0 (原始默认)")
    print("=" * 80)

loss.v8DetectionLoss.__init__ = vanilla_v8loss_init

print("✅ 所有修改已临时回滚到YOLOv8默认值")
print("✅ 使用safe_vanilla.yaml（不加载FT标签）")
print("=" * 80)

# ==================== 开始训练 ====================
from ultralytics import YOLO

# 使用纯净的YOLOv8n模型
model = YOLO('yolov8n.yaml')

# 训练参数（完全禁用数据增强）
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # ✅ 使用纯净配置
    epochs=10,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='yolov8n_pure',
    project='runs/detect',
    exist_ok=True,
    
    # ✅ 完全禁用数据增强
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.0,  # ✅ 不做任何平移
    scale=0.0,      # ✅ 不做任何缩放
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,     # ✅ 不做任何翻转
    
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

