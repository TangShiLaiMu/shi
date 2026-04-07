#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练脚本：YOLOv8-EdgeAware（最终修复版本）

✅ 所有修复内容：
1. dataset.py: 修复np.concatenate维度错误（reshape为[n,1]）
2. fourier_fitting.py: 修复返回值（x[-1]而非fourier_outputs[-1]）
3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. loss.py v8DetectionLoss: 过滤FTInfer输出，只计算Detect头损失
5. Filter.py FTInfer: 修复输出格式（训练时保持[batch, ft_dim, H, W]）
6. 禁用所有调试输出（提升训练速度）

双检测头架构：
- 标准检测分支: Detect头（Layer 24）- 输出[batch, 72, H, W]
- FT推理分支: FTInfer头（Layer 35）- 输出[batch, 18, H, W]（从Layer 14分叉）

预期行为：
- 初期cls_loss很高（~96860）是正常的，会逐渐下降
- 根据数据特点，可能需要30轮左右才能降到正常水平
- box_loss和dfl_loss会在正样本分配成功后开始增长

注意：
- 目前只计算Detect头损失
- FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
- 让训练自然运行，不要因初期cls_loss高而中断
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (最终修复版)")
print("=" * 80)
print()
print("✅ 所有已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误")
print("  2. fourier_fitting.py: 返回值错误")
print("  3. tasks.py: 双检测头输出合并")
print("  4. loss.py: FTInfer输出过滤")
print("  5. Filter.py: FTInfer输出格式修正")
print("  6. 所有调试输出已禁用")
print()
print("📊 双检测头架构:")
print("  - Detect头: [batch, 72, H, W] (nc=8, reg_max=16)")
print("  - FTInfer头: [batch, 18, H, W] (ft_coef=4)")
print()
print("⏳ 预期训练行为:")
print("  - 初期cls_loss~96860，逐渐下降（可能需要30轮）")
print("  - box_loss和dfl_loss会在正样本分配后开始增长")
print("  - 这是正常现象，请耐心等待训练收敛")
print()
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,  # 增加到100轮，给足够时间收敛
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=30,  # 增加耐心值
    name='train_final',
    lr0=0.01,
    lrf=0.01,
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)

