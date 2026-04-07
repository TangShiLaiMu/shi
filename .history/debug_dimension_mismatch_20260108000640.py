#!/usr/bin/env python3
"""
调试维度不匹配问题
"""

import torch
from ultralytics import YOLO
from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss

print("=" * 80)
print("调试维度不匹配问题")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
model = model.model.train()

# 创建虚拟batch
batch = {
    'img': torch.randn(2, 3, 640, 640),
    'cls': torch.randint(0, 8, (10, 1)).float(),
    'bboxes': torch.rand(10, 4),
    'batch_idx': torch.tensor([0,0,0,0,0,1,1,1,1,1]).long(),
}

ft_length = 26
batch['fourier_targets'] = torch.randn(10, ft_length)
batch['ft_batch_idx'] = batch['batch_idx']

# 创建损失函数
loss_fn = ImprovedFourierDetectionLoss(
    model,
    use_gradient_stop=False
)

# 前向传播
print("\n1. 前向传播...")
outputs = model(batch['img'])

print(f"\n2. 输出数量: {len(outputs)}")
for i, out in enumerate(outputs):
    print(f"   Output {i}: {out.shape}")

# 检查detection_feats
detection_feats = outputs[:3]
print(f"\n3. Detection特征:")
for i, feat in enumerate(detection_feats):
    h, w = feat.shape[2:]
    num_points = h * w
    print(f"   P{i+3}: {feat.shape} → {num_points} points")

total_points = sum(f.shape[2] * f.shape[3] for f in detection_feats)
print(f"   总点数: {total_points}")

# 尝试make_anchors
print(f"\n4. 生成anchor_points...")
from ultralytics.utils.tal import make_anchors

stride = loss_fn.stride
print(f"   stride: {stride}")

anchor_points, stride_tensor = make_anchors(detection_feats, stride, 0.5)
print(f"   anchor_points shape: {anchor_points.shape}")
print(f"   stride_tensor shape: {stride_tensor.shape}")

# 准备预测
print(f"\n5. 准备预测...")
pred_distri, pred_scores = torch.cat([xi.view(detection_feats[0].shape[0], loss_fn.no, -1) for xi in detection_feats], 2).split(
    (loss_fn.reg_max * 4, loss_fn.nc), 1
)
pred_distri = pred_distri.permute(0, 2, 1).contiguous()
pred_scores = pred_scores.permute(0, 2, 1).contiguous()

print(f"   pred_distri shape: {pred_distri.shape}")
print(f"   pred_scores shape: {pred_scores.shape}")

# 尝试bbox_decode
print(f"\n6. 尝试bbox_decode...")
print(f"   anchor_points: {anchor_points.shape}")
print(f"   pred_distri: {pred_distri.shape}")

try:
    pred_bboxes = loss_fn.bbox_decode(anchor_points, pred_distri)
    print(f"   ✅ 成功! pred_bboxes shape: {pred_bboxes.shape}")
except RuntimeError as e:
    print(f"   ❌ 失败: {e}")
    print(f"\n   分析:")
    print(f"   - anchor_points数量: {anchor_points.shape[1]}")
    print(f"   - pred_distri数量: {pred_distri.shape[1]}")
    print(f"   - 差异: {pred_distri.shape[1] - anchor_points.shape[1]}")

print("\n" + "=" * 80)

