#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (纯净版 - 无EdgeGuided)

重大发现：
  - YOLOv8n标准:         0.719 ✅
  - EdgeGuided (无FT):    0.513 ❌ (-29%)
  - EdgeGuided + FT:     0.612 ❌ (-15%)
  
解决方案：
  - 移除有害的EdgeGuided架构
  - 保留有效的傅里叶功能
  - 预期性能：0.75-0.82+ 🚀
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (纯净版)")
print("="*80)
print()
print("📊 性能预期:")
print("  YOLOv8n标准:    0.719 (已验证)")
print("  + 傅里叶功能:   +19% (已验证)")
print("  预期 mAP50:    0.75-0.82+")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

# 训练参数（与YOLOv8n标准完全相同 + 傅里叶参数）
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_pure',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    use_gradient_stop=True,  # 先用梯度停止，稳定训练
    ft_xy_weight=0.1,
    ft_coef_weight=0.004,
    
    # 学习率（与YOLOv8n标准一致）
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重（与YOLOv8n标准一致）
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 数据增强（与YOLOv8n标准一致）
    mosaic=0.0,
    mixup=0.0,
    translate=0.0,
    scale=0.0,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
)

print("\n" + "="*80)
print("✅ YOLOv8n + Fourier训练完成！")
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
print(f"  YOLOv8n标准:         0.719")
print(f"  EdgeGuided + FT:     0.612")
print(f"  YOLOv8n + FT (纯):   {mAP50:.4f}")
print()

if mAP50 > 0.719:
    improvement = (mAP50 - 0.719) / 0.719 * 100
    print(f"🎉 成功！提升了 {improvement:.1f}%")
    print("   ✅ 傅里叶功能在标准架构上有效！")
elif mAP50 > 0.612:
    improvement = (mAP50 - 0.612) / 0.612 * 100
    print(f"✅ 性能提升！比EdgeGuided+FT好 {improvement:.1f}%")
    print("   ✅ 证明EdgeGuided是拖累因素")
else:
    print("⚠️  性能未达预期，需要进一步分析")

print("="*80)

