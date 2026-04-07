#!/usr/bin/env python3
"""
训练 Edge + Fourier 完全融合模型

来源合并：
  yolov8n-EdgeOnly.yaml        (OptimizedGSCNN_edge + EdgeFusion)
  yolov8n-Fourier-Separated.yaml (特征分离 + FTInfer双头)

架构说明 (yolov8n-Edge-Fourier.yaml)：
  Backbone：
    层0  OptimizedGSCNN_edge  → 提取边缘特征存入 global_state
    层1-8  标准YOLOv8n backbone
    层9  EdgeFusion           → 读取 global_state，融合边缘特征到P5
    层10 SPPF

  Head：
    层11-22  FPN Neck（标准）
    层23-25  特征分离（1x1卷积，FTInfer专用，避免梯度冲突）
    层26     Detect  [16,19,22]  标准检测
    层27     FTInfer [23,24,25]  傅里叶轮廓预测
"""

import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🎯  Edge + Fourier 融合模型训练")
print("=" * 80)
print()
print("📦 模型架构 (yolov8n-Edge-Fourier.yaml):")
print("  [Backbone]")
print("    ├─ OptimizedGSCNN_edge (层0)：边缘特征提取 → global_state")
print("    ├─ YOLOv8n layers  (层1-8)：标准骨干网络")
print("    ├─ EdgeFusion      (层9) ：P5边缘融合(from global_state)")
print("    └─ SPPF            (层10)：空间金字塔池化")
print("  [Head]")
print("    ├─ FPN Neck        (层11-22)：特征金字塔")
print("    ├─ 特征分离        (层23-25)：1x1Conv，FTInfer专用分支")
print("    ├─ Detect          (层26)  ：[16,19,22] 标准检测")
print("    └─ FTInfer         (层27)  ：[23,24,25] 傅里叶轮廓")
print()
print("🎯 性能预期:")
print("  YOLOv8n baseline:     ~0.68")
print("  + Edge only:          ~0.54+ (边缘模块修复后)")
print("  + Fourier-Separated:  ~0.75+")
print("  本模型目标:            >0.68 (边缘+傅里叶协同)")
print()
print("=" * 80)
print()

# ===== 创建融合模型 =====
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Edge-Fourier.yaml')

# ===== 提高 Fourier 损失权重 =====
# 诊断发现：ft_total 仅占检测损失的 ~1.3%，傅里叶梯度信号太弱
# 目标：提升到 ~10%，使轮廓预测有足够的学习信号
# ImprovedFourierDetectionLoss 会读取 FTInfer 模块的这两个属性
for m in model.model.model:
    if m.__class__.__name__ in ('FTInfer', 'EdgeFourierHead'):
        m.ft_xy_weight   = 1.0   # 中心点损失权重（保持）
        m.ft_coef_weight = 80.0  # 系数损失权重（原10→80，使Fourier占比~10%）
        print(f"✅ [FTInfer] ft_xy_weight={m.ft_xy_weight}, ft_coef_weight={m.ft_coef_weight}")

# ===== 训练 =====
results = model.train(
    # 数据集
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    workers=8,

    # 输出目录
    name='edge_fourier',
    project='runs/train',
    exist_ok=True,

    # 优化器（来自两个成功配置的共同设置）
    optimizer='SGD',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,

    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,

    # 数据增强（来自 Fourier-Separated 成功配置）
    mosaic=1.0,
    mixup=0.1,
    translate=0.1,
    scale=0.5,
    degrees=0.0,    # 禁用旋转（保护傅里叶系数的方向一致性）
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    erasing=0.4,
    auto_augment='randaugment',
    close_mosaic=10,

    # 其他
    amp=True,
    verbose=True,
    plots=True,
    seed=0,
    val=True,
    cache=False,
    iou=0.2,
)

# ===== 结果汇报 =====
print()
print("=" * 80)
print("✅  训练完成！")
print("=" * 80)

try:
    mAP50_95  = results.results_dict.get('metrics/mAP50-95(B)', 0)
    mAP50     = results.results_dict.get('metrics/mAP50(B)', 0)
    recall    = results.results_dict.get('metrics/recall(B)', 0)
    precision = results.results_dict.get('metrics/precision(B)', 0)

    print()
    print("📊 最终性能：")
    print(f"  mAP50-95 : {mAP50_95:.4f}")
    print(f"  mAP50    : {mAP50:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    print()
    print("📈 对比基准：")
    print(f"  YOLOv8n baseline : 0.68")
    print(f"  本模型结果       : {mAP50_95:.4f}")

    delta = mAP50_95 - 0.68
    sign  = "+" if delta >= 0 else ""
    print(f"  vs baseline      : {sign}{delta:.4f}  ({sign}{delta/0.68*100:.1f}%)")
    print()

    if mAP50_95 > 0.68:
        print("🎉  超越基线！边缘+傅里叶协同生效！")
    elif mAP50_95 > 0.54:
        print("✅  接近基线，边缘+傅里叶模块正常工作")
    else:
        print("⚠️  低于预期，请检查 runs/train/edge_fourier/ 中的日志")

except Exception as e:
    print(f"⚠️  无法解析指标: {e}")
    print("   请查看: runs/train/edge_fourier/results.csv")

print()
print("📁 结果目录: runs/train/edge_fourier/")
print("=" * 80)
