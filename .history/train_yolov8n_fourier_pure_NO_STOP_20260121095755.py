#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (关闭梯度停止)

问题诊断：
  - results12 (gradient_stop=True):  0.630 (-12% vs YOLOv8n)
  
解决方案：
  - 关闭梯度停止，让FTInfer真正学习
  - 预期性能：0.75+ (希望 > 0.719)
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (关闭梯度停止)")
print("="*80)
print()
print("🔍 问题分析:")
print("  results12 (gradient_stop=True): 0.630 (-12%)")
print("  原因: FTInfer没有学习，产生噪声")
print()
print("💡 解决方案:")
print("  use_gradient_stop=False")
print("  让FTInfer真正学习")
print()
print("📊 预期:")
print("  最好: mAP50 > 0.75 (超越YOLOv8n)")
print("  中等: mAP50 = 0.68-0.72")
print("  最差: mAP50 = 0.60-0.65")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

# 训练参数
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_NO_GRADIENT_STOP',
    project='runs/detect',
    exist_ok=True,
    
    # 🔧 傅里叶参数
    # 注意：use_gradient_stop已在损失函数中设置为False（默认值）
    ft_coef=4,
    n_loop=8,
    ft_xy_weight=0.1,
    ft_coef_weight=0.004,
    
    # 其他参数（与results11/results12一致）
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    mosaic=0.0,
    mixup=0.0,
    translate=0.0,
    scale=0.0,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    verbose=True,
    plots=True,
    seed=0,
)

print("\n" + "="*80)
print("✅ 训练完成！")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)

print("📊 最终结果:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  mAP50-95:  {mAP50_95:.4f}")
print()

print("📊 性能对比:")
print(f"  YOLOv8n标准:                 0.719")
print(f"  YOLOv8n + FT (gradient_stop=True):  0.630 (-12%)")
print(f"  YOLOv8n + FT (gradient_stop=False): {mAP50:.4f}")
print()

if mAP50 > 0.719:
    improvement = (mAP50 - 0.719) / 0.719 * 100
    print(f"🎉 成功！超越YOLOv8n标准 {improvement:.1f}%")
    print("   ✅ 傅里叶功能在标准架构上有效！")
    print("   ✅ 梯度停止是问题所在！")
elif mAP50 > 0.630:
    improvement = (mAP50 - 0.630) / 0.630 * 100
    print(f"✅ 改善！比gradient_stop=True好 {improvement:.1f}%")
    print("   ✅ 关闭梯度停止有帮助")
    print("   ⚠️  但仍未超越YOLOv8n标准")
    print("   → 可能需要特征分离（方案B）")
else:
    print("⚠️  性能未改善，可能需要：")
    print("   1. 调整傅里叶损失权重")
    print("   2. 创建独立特征分支（方案B）")
    print("   3. 分析梯度冲突问题")

print("="*80)

