#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (完全禁用几何增强版)

关键修复：
  1. 移除FTInfer头中的Tanh激活函数
  2. 完全禁用所有几何变换（包括mosaic/mixup/copy_paste）
  3. 只保留颜色增强，保护ft_coeffs完整性

预期：
  如果真实轮廓数据有效，性能应该至少恢复到YOLOv8n baseline (0.719)
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (完全禁用几何增强版)")
print("="*80)
print()
print("🔥 关键配置:")
print("  1. 移除FTInfer头中的Tanh激活函数 ✅")
print("  2. 完全禁用所有几何变换（mosaic/mixup/copy_paste/perspective/等）")
print("  3. 只保留颜色增强（HSV），完全保护ft_coeffs")
print("  4. 傅里叶损失权重: ft_xy_weight=0.1, ft_coef_weight=0.004 (YOLOv5-FT官方值)")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_NO_GEO_AUG',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 学习率（与YOLOv8n baseline一致）
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # ❌ 完全禁用所有几何变换
    mosaic=0.0,         # 禁用mosaic
    mixup=0.0,          # 禁用mixup  
    copy_paste=0.0,     # 禁用copy_paste
    degrees=0.0,        # 禁用旋转
    translate=0.0,      # 禁用平移
    scale=0.0,          # 禁用缩放
    shear=0.0,          # 禁用剪切
    perspective=0.0,    # 禁用透视
    flipud=0.0,         # 禁用上下翻转
    fliplr=0.0,         # 禁用左右翻转（也可能破坏ft_coeffs）
    
    # ✅ 保留颜色增强（不影响ft_coeffs）
    hsv_h=0.015,        # 启用HSV-H
    hsv_s=0.7,          # 启用HSV-S
    hsv_v=0.4,          # 启用HSV-V
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    cache=False,  # 不使用cache
)

print("\n" + "="*80)
print("✅ YOLOv8n + Fourier (完全禁用几何增强版) 训练完成")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)

print("📊 性能对比:")
print(f"  YOLOv8n标准:                              0.719")
print(f"  YOLOv8n + FT (矩形数据):                   0.606-0.631")
print(f"  YOLOv8n + FT (真实轮廓+无增强+Tanh):        0.591")
print(f"  YOLOv8n + FT (真实轮廓+恢复版):            0.593")
print(f"  YOLOv8n + FT (真实轮廓+完全禁用几何增强):  {mAP50:.4f}")
print()

if mAP50 > 0.719:
    print("🎉🎉🎉 成功！超越YOLOv8n baseline！")
    print(f"   提升: +{(mAP50-0.719)/0.719*100:.1f}%")
    print("   ✅ 真实轮廓数据有效！")
    print("   ⚠️  但性能仍受限于缺少数据增强")
    print("   📌 下一步：实现正确的ft_coeffs仿射变换，启用数据增强")
elif mAP50 > 0.65:
    print("✅ 改善！比之前好")
    print(f"   vs results20: +{mAP50-0.593:.3f}")
    print("   📌 说明ft_coeffs数据有效，但需要实现正确的变换")
else:
    print("⚠️  仍未改善")
    print("   可能ft_coeffs本身有问题，或损失函数需要调整")

print("="*80)

