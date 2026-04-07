#!/usr/bin/env python3
"""
🔧 YOLOv8n + Fourier Transform Training (归一化修复版)

修复:
1. ✅ ft_coeffs归一化循环 (Mosaic反归一化 → RandomPerspective重新归一化)
2. ✅ 数据对齐 (YOLODataset.__getitem__最终对齐)
3. ✅ 仿射变换 (apply_ft_coeffs)
4. ✅ 调试输出 (跟踪ft_coeffs流程)
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

def main():
    from ultralytics import YOLO
    
    print("="*80)
    print("🚀 YOLOv8n + Fourier Transform Training (归一化修复版)")
    print("="*80)
    
    # 检查数据集路径
    data_yaml = "/root/autodl-tmp/calibration_dataset/data.yaml"
    if not os.path.exists(data_yaml):
        print(f"❌ 错误: 找不到数据集配置文件: {data_yaml}")
        return
    
    print(f"✅ 数据集: {data_yaml}")
    
    # 加载模型
    model_yaml = "ultralytics/cfg/models/v8/yolov8n_fourier.yaml"
    if not os.path.exists(model_yaml):
        print(f"❌ 错误: 找不到模型配置文件: {model_yaml}")
        return
    
    print(f"✅ 模型配置: {model_yaml}")
    
    # 创建模型
    model = YOLO(model_yaml)
    print(f"✅ 模型已加载")
    
    # 检查是否有FTInfer头
    if hasattr(model.model, 'model') and hasattr(model.model.model[-1], 'ftinfer'):
        print(f"✅ FTInfer头已启用")
        ftinfer = model.model.model[-1].ftinfer
        print(f"   - ft_xy_weight: {ftinfer.ft_xy_weight}")
        print(f"   - ft_coef_weight: {ftinfer.ft_coef_weight}")
    else:
        print(f"⚠️ 警告: 未检测到FTInfer头")
    
    # 训练参数
    print(f"\n{'='*80}")
    print(f"📋 训练配置:")
    print(f"{'='*80}")
    
    train_args = {
        "data": data_yaml,
        "epochs": 100,
        "batch": 16,
        "imgsz": 640,
        "device": 0,
        "workers": 8,
        "project": "runs/train",
        "name": "yolov8n_fourier_normalized",
        "patience": 50,
        "save": True,
        "plots": True,
        "val": True,
        
        # 数据增强 - 全部启用
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        
        # 优化器
        "optimizer": "SGD",
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        
        # 其他
        "verbose": True,
        "seed": 0,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "cos_lr": False,
        "close_mosaic": 10,
        "resume": False,
        "amp": True,
        "fraction": 1.0,
        "profile": False,
        "overlap_mask": True,
        "mask_ratio": 4,
        "dropout": 0.0,
        "val_period": 1,
        "save_period": -1,
    }
    
    for key, value in train_args.items():
        print(f"   {key:20s} = {value}")
    
    print(f"\n{'='*80}")
    print(f"🎯 关键修复:")
    print(f"{'='*80}")
    print(f"1. ✅ ft_coeffs归一化循环:")
    print(f"      归一化 → Mosaic反归一化 → apply_ft_coeffs → 重新归一化 ✅")
    print(f"2. ✅ 数据对齐: YOLODataset.__getitem__强制对齐ft_coeffs和cls")
    print(f"3. ✅ 仿射变换: apply_ft_coeffs正确变换ft_coeffs")
    print(f"4. ✅ 调试输出: 跟踪ft_coeffs在整个pipeline中的变化")
    
    print(f"\n{'='*80}")
    print(f"📈 预期结果:")
    print(f"{'='*80}")
    print(f"   - fourier_targets non-zero > 0")
    print(f"   - ft_xy_loss: 0.1-1.0")
    print(f"   - ft_coef_loss: 0.01-0.1")
    print(f"   - mAP50: 0.70-0.82+")
    
    print(f"\n{'='*80}")
    print(f"▶️ 开始训练...")
    print(f"{'='*80}\n")
    
    # 开始训练
    results = model.train(**train_args)
    
    print(f"\n{'='*80}")
    print(f"✅ 训练完成!")
    print(f"{'='*80}")
    print(f"📊 最终结果:")
    print(f"   - mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"   - mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    print(f"   - Precision: {results.results_dict.get('metrics/precision(B)', 'N/A'):.4f}")
    print(f"   - Recall: {results.results_dict.get('metrics/recall(B)', 'N/A'):.4f}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()



