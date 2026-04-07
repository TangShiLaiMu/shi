#!/usr/bin/env python3
"""
测试Fourier损失修复效果
"""

import torch
from ultralytics import YOLO
from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss

print("=" * 80)
print("🧪 测试Fourier损失修复")
print("=" * 80)

# 1. 加载模型
print("\n1. 加载模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
model_obj = model.model.train()

# 2. 创建虚拟batch
print("\n2. 创建虚拟batch...")
batch = {
    'img': torch.randn(2, 3, 640, 640),
    'cls': torch.randint(0, 8, (10, 1)).float(),
    'bboxes': torch.rand(10, 4) * 640,  # xyxy格式，像素坐标
    'batch_idx': torch.tensor([0,0,0,0,0,1,1,1,1,1]).long(),
}

# 生成虚拟Fourier targets（像素坐标）
ft_length = 26  # 2 + 4*6
batch['fourier_targets'] = torch.rand(10, ft_length) * 100  # 像素坐标
batch['ft_batch_idx'] = batch['batch_idx']

print(f"   Batch信息:")
print(f"   - 图像数: {batch['img'].shape[0]}")
print(f"   - GT数: {batch['bboxes'].shape[0]}")
print(f"   - bbox范围: [{batch['bboxes'].min():.1f}, {batch['bboxes'].max():.1f}]")
print(f"   - fourier_targets范围: [{batch['fourier_targets'].min():.1f}, {batch['fourier_targets'].max():.1f}]")

# 3. 创建损失函数
print("\n3. 创建损失函数...")
loss_fn = ImprovedFourierDetectionLoss(
    model_obj,
    use_gradient_stop=False,
    ft_xy_weight=0.25,  # YOLOv5-FT默认
    ft_coef_weight=0.01  # YOLOv5-FT默认
)

# 4. 前向传播
print("\n4. 前向传播...")
outputs = model_obj(batch['img'])

print(f"   输出数量: {len(outputs)}")
for i, out in enumerate(outputs):
    print(f"   Output {i}: {out.shape}")

# 5. 计算损失
print("\n5. 计算损失...")
try:
    total_loss, loss_items = loss_fn(outputs, batch)
    
    print(f"\n📊 损失统计:")
    print(f"   box_loss: {loss_items[0].item():.6f}")
    print(f"   cls_loss: {loss_items[1].item():.6f}")
    print(f"   dfl_loss: {loss_items[2].item():.6f}")
    
    # 计算Detection损失总和
    box_weighted = loss_items[0].item() * 7.5
    cls_weighted = loss_items[1].item() * 0.5
    dfl_weighted = loss_items[2].item() * 1.5
    detection_total = box_weighted + cls_weighted + dfl_weighted
    
    # Fourier损失（从total_loss推算）
    fourier_total = total_loss.item() - detection_total
    
    print(f"\n📊 加权后损失:")
    print(f"   Detection总计: {detection_total:.6f}")
    print(f"   Fourier总计:   {fourier_total:.6f}")
    print(f"   总损失:       {total_loss.item():.6f}")
    print(f"\n   Fourier占比: {fourier_total/total_loss.item()*100:.2f}%")
    
    # 评估
    print(f"\n✅ 成功！")
    
    if fourier_total / total_loss.item() < 0.01:
        print(f"   ⚠️ Fourier损失占比<1%，可能bbox缩放未生效")
    elif fourier_total / total_loss.item() > 0.3:
        print(f"   ⚠️ Fourier损失占比>30%，可能过大")
    else:
        print(f"   ✅ Fourier损失占比合理（1-30%）")
    
except Exception as e:
    print(f"   ❌ 失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)

