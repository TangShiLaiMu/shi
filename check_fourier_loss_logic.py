#!/usr/bin/env python3
"""
检查傅里叶损失函数的逻辑问题
重点：预测和目标的尺度是否匹配
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO

print("="*80)
print("🔍 傅里叶损失函数逻辑检查")
print("="*80)
print()

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')
model.model.eval()

# 创建假数据
batch_size = 2
img = torch.randn(batch_size, 3, 640, 640)

# 创建GT数据
batch = {
    'img': img,
    'cls': torch.tensor([[0], [1], [2]], dtype=torch.float32),  # 3个目标
    'bboxes': torch.tensor([
        [0.3, 0.3, 0.5, 0.5],  # 归一化坐标 (0-1)
        [0.6, 0.6, 0.8, 0.8],
        [0.1, 0.1, 0.2, 0.2],
    ], dtype=torch.float32),
    'batch_idx': torch.tensor([0, 0, 1], dtype=torch.long),  # batch索引
}

# 创建傅里叶目标（模拟从bbox生成）
from ultralytics.data.ft_utils import compute_coefficients
import numpy as np

ft_targets = []
for i in range(3):
    xc = (batch['bboxes'][i, 0] + batch['bboxes'][i, 2]) / 2
    yc = (batch['bboxes'][i, 1] + batch['bboxes'][i, 3]) / 2
    w = batch['bboxes'][i, 2] - batch['bboxes'][i, 0]
    h = batch['bboxes'][i, 3] - batch['bboxes'][i, 1]
    
    # 矩形四个顶点（归一化坐标）
    ft_p = [
        xc - w / 2, yc - h / 2,  # 左上
        xc + w / 2, yc - h / 2,  # 右上
        xc + w / 2, yc + h / 2,  # 右下
        xc - w / 2, yc + h / 2,  # 左下
    ]
    
    # 转换为numpy
    ft_p_np = [coord.item() for coord in ft_p]
    
    # 计算傅里叶系数
    ft_coef = compute_coefficients(ft_p_np, terms=4, interp=True)
    ft_targets.append(ft_coef)

ft_targets = torch.tensor(ft_targets, dtype=torch.float32)  # [3, 18]

print("📊 生成的傅里叶目标:")
print(f"  shape: {ft_targets.shape}")
print(f"  xy (a0, c0) 范围: [{ft_targets[:, :2].min():.6f}, {ft_targets[:, :2].max():.6f}]")
print(f"  系数范围: [{ft_targets[:, 2:].min():.6f}, {ft_targets[:, 2:].max():.6f}]")
print()

# 添加到batch
batch['fourier_targets'] = ft_targets
batch['ft_batch_idx'] = batch['batch_idx']

print("📦 Batch数据:")
print(f"  bboxes: {batch['bboxes']}")
print(f"  bbox范围: [{batch['bboxes'].min():.4f}, {batch['bboxes'].max():.4f}]")
print(f"  bbox类型: {'归一化 (0-1)' if batch['bboxes'].max() <= 1.0 else '像素坐标'}")
print()

# 前向传播
with torch.no_grad():
    preds = model.model(img)

print(f"✅ 前向传播成功")
print(f"  输出数量: {len(preds)}")
for i, pred in enumerate(preds):
    print(f"  输出{i}: {pred.shape}")
print()

# 初始化损失函数
print("初始化损失函数...")
from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss

# 检查默认的use_gradient_stop值
criterion = ImprovedFourierDetectionLoss(
    model.model,
    tal_topk=10,
    ft_xy_weight=0.1,
    ft_coef_weight=0.004,
)

print(f"\n损失函数配置:")
print(f"  use_gradient_stop: {criterion.use_gradient_stop}")
print(f"  ft_xy_weight: {criterion.ft_xy_weight}")
print(f"  ft_coef_weight: {criterion.ft_coef_weight}")
print()

# 添加调试hook到损失函数
original_compute = criterion._compute_fourier_loss_unified

def debug_compute(fourier_feats, fourier_targets, batch, 
                  fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size):
    """带调试的损失计算"""
    print("\n" + "="*80)
    print("🔍 傅里叶损失计算详细分析")
    print("="*80)
    
    # 检查gt_bboxes
    gt_bboxes = batch['bboxes']
    print(f"\n1️⃣ GT BBoxes:")
    print(f"   shape: {gt_bboxes.shape}")
    print(f"   范围: [{gt_bboxes.min():.6f}, {gt_bboxes.max():.6f}]")
    print(f"   类型: {'归一化 (0-1)' if gt_bboxes.max() <= 1.0 else '像素坐标'}")
    
    # 调用原始函数
    xy_loss, coef_loss = original_compute(
        fourier_feats, fourier_targets, batch,
        fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size
    )
    
    print(f"\n2️⃣ 损失结果:")
    print(f"   xy_loss: {xy_loss.item():.6f}")
    print(f"   coef_loss: {coef_loss.item():.6f}")
    print(f"   加权: {0.1 * xy_loss.item() + 0.004 * coef_loss.item():.6f}")
    
    return xy_loss, coef_loss

criterion._compute_fourier_loss_unified = debug_compute

# 计算损失
print("\n计算损失...")
try:
    model.model.train()
    loss, loss_items = criterion(preds, batch)
    
    print("\n" + "="*80)
    print("✅ 损失计算成功")
    print("="*80)
    print(f"  total_loss: {loss.item():.6f}")
    print(f"  loss_items: {loss_items}")
    print()
    
except Exception as e:
    print(f"\n❌ 损失计算失败: {e}")
    import traceback
    traceback.print_exc()

print("="*80)
print("🎯 问题检查清单")
print("="*80)
print()
print("检查项目:")
print("  1. gt_bboxes是归一化还是像素坐标？")
print("  2. bbox_w, bbox_h的计算是否正确？")
print("  3. 傅里叶系数缩放的尺度是否匹配？")
print("  4. 预测和目标的数值范围是否接近？")
print()
print("="*80)

