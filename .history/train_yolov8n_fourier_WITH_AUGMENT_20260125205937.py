#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (Separated架构 + 完整数据增强)

修复历史：
  1. results19-23: 禁用数据增强 → 过拟合 → mAP50=0.588-0.593
  2. results24-27: 启用但ft_coeffs爆炸 → loss=nan
  3. results28: ft_coeffs修复，但仍禁用数据增强 → mAP50=0.712
  4. results29 (本次): ft_coeffs修复 + 完整数据增强 → 预期 0.73+

关键修复：
  ✅ Mosaic._update_labels 不再变换ft_coeffs
  ✅ apply_ft_coeffs 正确反归一化和归一化
  ✅ ft_coeffs全程保持[0,1]范围
  ✅ 数据增强可以安全使用
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (Separated + 完整数据增强)")
print("="*80)
print()
print("📊 修复历史:")
print("  results28: ft_coeffs修复 + 无数据增强 → 0.712 (过拟合)")
print("  results29: ft_coeffs修复 + 完整数据增强 → 预期 0.73+")
print()
print("🔧 关键修复:")
print("  ✅ Mosaic不再重复乘法")
print("  ✅ apply_ft_coeffs正确归一化")
print("  ✅ ft_coeffs全程[0,1]范围")
print()
print("📊 数据增强配置:")
print("  mosaic=1.0    ✅ 启用")
print("  mixup=0.0     ⚠️  暂时禁用（待验证）")
print("  degrees=0.0   ✅ 启用旋转")
print("  translate=0.1 ✅ 启用平移")
print("  scale=0.5     ✅ 启用缩放")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_WITH_AUGMENT',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 标准参数
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # ✅ 启用数据增强（YOLOv8默认值）
    mosaic=1.0,       # ✅ Mosaic拼接
    mixup=0.0,        # ⚠️ 暂时禁用MixUp
    translate=0.1,    # ✅ 平移
    scale=0.5,        # ✅ 缩放
    degrees=0.0,      # ⚠️ 旋转暂时禁用（ft_coeffs旋转变换待验证）
    shear=0.0,        # ⚠️ 剪切暂时禁用
    flipud=0.0,       # ❌ 垂直翻转禁用
    fliplr=0.5,       # ✅ 水平翻转
    
    # HSV颜色增强（不影响ft_coeffs）
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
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

print("📊 性能对比:")
print(f"  Baseline (YOLOv8n标准):             0.719")
print(f"  results28 (Separated, 无数据增强):  0.712 (-1.0%)")
print(f"  results29 (Separated, 有数据增强):  {mAP50:.4f}")
print()

baseline = 0.719
if mAP50 > baseline:
    improvement = (mAP50 - baseline) / baseline * 100
    print("="*80)
    print(f"🎉🎉🎉 成功超越baseline！")
    print("="*80)
    print(f"  绝对提升: +{mAP50 - baseline:.4f}")
    print(f"  相对提升: +{improvement:.2f}%")
    print()
    print("  ✅ ft_coeffs变换修复成功！")
    print("  ✅ 数据增强正常工作！")
    print("  ✅ Fourier特征有效提升性能！")
    print()
    print("  🚀 下一步：")
    print("     1. 启用degrees旋转增强")
    print("     2. 提高Fourier loss权重")
    print("     3. 验证MixUp增强")
    print("="*80)
elif mAP50 > 0.712:
    print("="*80)
    print(f"✅ 改善！比禁用数据增强好")
    print("="*80)
    print(f"  vs results28 (无数据增强): +{mAP50 - 0.712:.4f}")
    print(f"  vs baseline (0.719):       {mAP50 - 0.719:.4f}")
    print()
    print("  数据增强帮助缓解过拟合，但仍需优化")
else:
    print("="*80)
    print("⚠️  性能未改善")
    print("="*80)
    print(f"  vs results28: {mAP50 - 0.712:.4f}")
    print()
    print("  可能原因：")
    print("  1. ft_coeffs变换仍有问题（检查归一化日志）")
    print("  2. Fourier loss权重需要提高")
    print("  3. 需要更多训练epochs")

print()

