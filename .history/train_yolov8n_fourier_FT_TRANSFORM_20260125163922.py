#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
YOLOv8n-Fourier训练脚本 - FT系数变换版本
==========================================

🎯 关键修复: 实现了数据增强中的ft_coeffs仿射变换（参考YOLOv5-FT）

核心改进：
---------
1. ✅ 在RandomPerspective中实现了apply_ft_coeffs方法
2. ✅ 使用仿射变换矩阵M正确变换傅里叶系数
3. ✅ 重新启用数据增强（现在ft_coeffs可以正确变换了）
4. ✅ 使用平衡的傅里叶损失权重（25x基础值）

训练配置：
---------
- 模型: yolov8n-Fourier-Pure.yaml
- 数据增强: 完全启用（YOLOv8默认参数）
  - degrees: 0.0 (旋转)
  - translate: 0.1 (平移)
  - scale: 0.5 (缩放)
  - shear: 0.0 (剪切)
  - perspective: 0.0001 (透视)
  - flipud: 0.0 (垂直翻转)
  - fliplr: 0.5 (水平翻转)
  - mosaic: 1.0 (马赛克增强)
  - mixup: 0.0 (混合增强)
  - copy_paste: 0.0 (复制粘贴)
  
- 傅里叶损失权重:
  - ft_xy_weight: 2.5 (中心点损失权重)
  - ft_coef_weight: 0.1 (系数损失权重)
  
实验目标：
---------
- 验证ft_coeffs变换是否正确
- 观察启用数据增强后的模型泛化能力
- 目标mAP50: 0.70+

预期效果：
---------
- 训练损失和验证损失应更接近（减少过拟合）
- mAP50应稳定提升，不再大幅波动
- 傅里叶损失占比应在0.3-0.5%左右
"""

from ultralytics import YOLO
import torch

def main():
    print("=" * 80)
    print("🚀 开始训练: YOLOv8n-Fourier (FT系数变换版本)")
    print("=" * 80)
    
    # 检查GPU
    if torch.cuda.is_available():
        print(f"✅ 使用GPU: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("⚠️ 未检测到GPU，使用CPU训练")
    
    # 加载模型
    model = YOLO("ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml")
    
    print("\n📋 训练配置:")
    print("   - 数据增强: ✅ 完全启用（ft_coeffs可正确变换）")
    print("   - degrees=0.0, translate=0.1, scale=0.5")
    print("   - perspective=0.0001, fliplr=0.5")
    print("   - mosaic=1.0 (马赛克增强)")
    print("   - ft_xy_weight=2.5, ft_coef_weight=0.1")
    print("   - 期望傅里叶损失占比: 0.3-0.5%")
    
    # 训练参数
    results = model.train(
        # 数据配置
        data="ultralytics/cfg/datasets/safe.yaml",
        
        # 训练超参数
        epochs=100,
        batch=16,
        imgsz=640,
        
        # 优化器设置
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        
        # 数据增强 - 完全启用
        degrees=0.0,          # 旋转角度（保守）
        translate=0.1,        # 平移比例
        scale=0.5,            # 缩放范围
        shear=0.0,            # 剪切角度（保守）
        perspective=0.0001,   # 透视变换（保守）
        flipud=0.0,           # 垂直翻转（关闭）
        fliplr=0.5,           # 水平翻转（保持）
        mosaic=1.0,           # 马赛克增强（完全启用）
        mixup=0.0,            # 混合增强（关闭）
        copy_paste=0.0,       # 复制粘贴（关闭）
        
        # 颜色增强
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        
        # 训练设置
        device=0 if torch.cuda.is_available() else "cpu",
        workers=8,
        project="runs/train",
        name="yolov8n_fourier_ft_transform",
        exist_ok=False,
        pretrained=False,
        verbose=True,
        seed=0,
        deterministic=False,
        single_cls=False,
        rect=False,
        cos_lr=False,
        close_mosaic=10,
        
        # 验证设置
        val=True,
        save=True,
        save_period=-1,
        cache=False,
        
        # 其他
        amp=True,
        fraction=1.0,
        profile=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        
        # 早停
        patience=50,
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成!")
    print("=" * 80)
    
    # 评估
    print("\n📊 开始验证...")
    metrics = model.val()
    
    print("\n🎯 最终结果:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")

if __name__ == "__main__":
    main()

