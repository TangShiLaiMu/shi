#!/usr/bin/env python3
"""
训练 YOLO11n + EdgeFusion + Fourier 完全融合模型

升级说明（相比 YOLOv8n-Edge-Fourier）：
  C2f   → C3k2   （更深的 C3k 瓶颈块，特征表达更强）
  SPPF  → SPPF + C2PSA（新增注意力模块，增强全局感受野）
  其余设计完全继承（EdgeFusion位置、特征分离、双头）

架构（yolo11n-Edge-Fourier.yaml，共29层）：
  [Backbone 0-11]
    层0  OptimizedGSCNN_edge  → 提取边缘特征存入 global_state
    层1   Conv
    层2,4,6,8  C3k2          → YOLO11n核心模块（替代C2f）
    层3,5,7    Conv（下采样）
    层9  EdgeFusion           → 读 global_state，融合边缘到P5
    层10 SPPF
    层11 C2PSA                → YOLO11n新增注意力模块
  [Head 12-23]
    FPN Neck（C3k2代替C2f）
  [Feature Branch 24-26]
    1×1 Conv，为FTInfer创建独立特征空间
  [Heads 27-28]
    层27 Detect  [17,20,23]  标准检测
    层28 FTInfer [24,25,26]  傅里叶轮廓预测
"""

import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🎯  YOLO11n + EdgeFusion + Fourier 融合模型训练")
print("=" * 80)
print()
print("📦 模型架构 (yolo11n-Edge-Fourier.yaml):")
print("  [Backbone]")
print("    ├─ OptimizedGSCNN_edge (层0) ：边缘特征提取 → global_state")
print("    ├─ C3k2 × 4            (层2/4/6/8)：YOLO11n骨干（更强于C2f）")
print("    ├─ EdgeFusion          (层9) ：P5边缘融合")
print("    ├─ SPPF                (层10)：空间金字塔")
print("    └─ C2PSA               (层11)：YOLO11n注意力（全局感受野）")
print("  [Head]")
print("    ├─ FPN Neck C3k2       (层12-23)")
print("    ├─ 特征分离 1x1Conv    (层24-26)：FTInfer专用")
print("    ├─ Detect              (层27)  ：[17,20,23]")
print("    └─ FTInfer             (层28)  ：[24,25,26]")
print()
print("🔼 相比 YOLOv8n-Edge-Fourier 的升级：")
print("    C2f  → C3k2  (更深瓶颈，更强特征)")
print("    +C2PSA        (全局注意力，YOLO11n独有)")
print()
print("=" * 80)
print()

# ===== 创建 YOLO11n 融合模型 =====
model = YOLO('ultralytics/cfg/models/v8/yolo11n-Edge-Fourier.yaml')

# ===== 设置 Fourier 损失权重 =====
# 根据 YOLOv8 版本的训练诊断：ft_total 仅占检测损失 ~1.3%，需要放大
for m in model.model.model:
    if m.__class__.__name__ in ('FTInfer', 'EdgeFourierHead'):
        m.ft_xy_weight   = 1.0    # 中心点损失权重（保持）
        m.ft_coef_weight = 80.0   # 系数损失权重（10→80，使Fourier占比~10%）
        print(f"✅ [FTInfer] ft_xy_weight={m.ft_xy_weight}, ft_coef_weight={m.ft_coef_weight}")

print()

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
    name='yolo11_edge_fourier',
    project='runs/train',
    exist_ok=True,

    # 优化器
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

    # 数据增强
    mosaic=1.0,
    mixup=0.1,
    translate=0.1,
    scale=0.5,
    degrees=0.0,    # 禁用旋转（保护傅里叶系数方向一致性）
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

    baselines = [
        ("YOLOv8n baseline",           0.68),
        ("YOLOv8n-Edge-Fourier (v8)",  0.00),   # 填入实测值后更新
    ]
    print("📈 对比基准：")
    for name, val in baselines:
        if val > 0:
            delta = mAP50_95 - val
            sign  = "+" if delta >= 0 else ""
            print(f"  vs {name:30s}: {sign}{delta:.4f}  ({sign}{delta/val*100:.1f}%)")

    print()
    if mAP50_95 > 0.68:
        print("🎉  超越YOLOv8n基线！YOLO11n+Edge+Fourier 协同生效！")
    elif mAP50_95 > 0.54:
        print("✅  接近基线，模块工作正常，继续训练可提升")
    else:
        print("⚠️  低于预期，请检查 runs/train/yolo11_edge_fourier/ 中的日志")

except Exception as e:
    print(f"⚠️  无法解析指标: {e}")
    print("   请查看: runs/train/yolo11_edge_fourier/results.csv")

print()
print("📁 结果目录: runs/train/yolo11_edge_fourier/")
print("=" * 80)
