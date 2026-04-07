#!/usr/bin/env python3
"""
纯净YOLOv8n测试 - 临时回滚所有自定义修改
用于验证数据集本身是否有问题
"""
from ultralytics import YOLO
from ultralytics.utils import tal as tal_module
from ultralytics.utils import loss as loss_module

print("="*80)
print("🧪 纯净YOLOv8n测试")
print("   临时回滚所有自定义修改")
print("="*80)

# 1. 回滚tal.py的gt_(-32.0)修改
original_select_candidates = tal_module.TaskAlignedAssigner.select_candidates_in_gts

@staticmethod
def vanilla_select_candidates(xy_centers, gt_bboxes, eps=1e-9):
    """原版select_candidates_in_gts - 只选择bbox内部的anchor"""
    import torch
    n_anchors = xy_centers.shape[0]
    bs, n_boxes, _ = gt_bboxes.shape
    lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
    bbox_deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2).view(bs, n_boxes, n_anchors, -1)
    # 原版：只选择bbox内部（>eps）
    return bbox_deltas.amin(3).gt_(eps)

tal_module.TaskAlignedAssigner.select_candidates_in_gts = vanilla_select_candidates

# 2. 回滚loss.py的Assigner参数修改
original_loss_init = loss_module.v8DetectionLoss.__init__

def vanilla_loss_init(self, model, tal_topk=20, detect_only=False):
    """原版v8DetectionLoss.__init__ - 使用默认Assigner参数"""
    original_loss_init(self, model, tal_topk, detect_only)
    
    # 覆盖为YOLOv8默认参数
    print("\n" + "="*80)
    print("🔄 回滚Assigner参数到YOLOv8默认值:")
    print("  topk=13 (原始默认)")
    print("  alpha=1.0 (原始默认)")
    print("  beta=6.0 (原始默认)")
    print("="*80 + "\n")
    
    self.assigner = tal_module.TaskAlignedAssigner(
        topk=13,  # YOLOv8默认值
        num_classes=self.nc,
        alpha=1.0,  # YOLOv8默认值
        beta=6.0   # YOLOv8默认值
    )

loss_module.v8DetectionLoss.__init__ = vanilla_loss_init

# 3. 创建纯净YOLOv8n
model = YOLO('yolov8n.yaml')
model.model.yaml['nc'] = 8  # 设置类别数

print("✅ 所有修改已临时回滚到YOLOv8默认值")
print("="*80)

try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=10,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        patience=50,
        verbose=True,
        plots=True,
        name='yolov8n_vanilla',
        project='runs/detect',
        exist_ok=True,
        
        # 最轻数据增强
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        scale=0.05,
        translate=0.02,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
    )
    
    print("\n" + "="*80)
    print("✅ 纯净YOLOv8n测试完成！")
    print("="*80)
    print("\n💡 对比分析:")
    print("  如果纯净YOLOv8n的Instances>20:")
    print("    → 数据集OK，我们的修改有问题")
    print("    → 需要调整gt_(-32.0)或Assigner参数")
    print("\n  如果纯净YOLOv8n的Instances也<10:")
    print("    → 数据集本身有问题")
    print("    → 需要分析bbox大小、标注质量")
    print("="*80)
    
except KeyboardInterrupt:
    print("\n⚠️  手动中断训练")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()

