#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (优化版：提高权重 + 完整数据增强)

问题诊断（results28）：
  ✅ ft_coeffs数值范围正常：[0, 1]
  ✅ ft_xy_loss正常：0.026
  ✅ ft_coef_loss正常：0.012
  ❌ Fourier loss占比太低：1.75% (应该5-10%)
  ❌ 禁用数据增强 → 过拟合 → mAP50=0.712

解决方案：
  1. 提高Fourier权重：ft_xy 2.5→10, ft_coef 0.1→0.5
  2. 启用数据增强：mosaic, translate, scale, flip
  3. 预期Fourier loss占比：7-10%
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (优化版)")
print("="*80)
print()
print("📊 results28问题分析:")
print("  ✅ ft_coeffs范围正常：[0, 1]")
print("  ❌ Fourier loss占比：1.75% (太低！)")
print("  ❌ 无数据增强 → 过拟合")
print()
print("🔧 优化方案:")
print("  1. 提高权重：ft_xy 2.5→10, ft_coef 0.1→0.5")
print("  2. 启用数据增强")
print("  3. 预期Fourier loss占比：7-10%")
print()
print("="*80)
print()

# 🔧 修改Filter.py中的权重
import importlib
filter_module = importlib.import_module('ultralytics.nn.modules.network.Filter')

# 动态修改权重（训练前）
print("🔧 修改Fourier loss权重...")
original_init = filter_module.FTInfer.__init__

def patched_init(self, nc=80, ft_coef=4, ch=()):
    original_init(self, nc, ft_coef, ch)
    # 覆盖权重
    self.ft_xy_weight = 10.0    # 2.5 → 10 (4x)
    self.ft_coef_weight = 0.5   # 0.1 → 0.5 (5x)
    print(f"  ✅ ft_xy_weight: 2.5 → {self.ft_xy_weight}")
    print(f"  ✅ ft_coef_weight: 0.1 → {self.ft_coef_weight}")
    
    # 计算预期占比
    # 假设ft_xy_loss~0.026, ft_coef_loss~0.012, detection_loss~3.77
    expected_ft_loss = 0.026 * 10 + 0.012 * 0.5
    expected_ratio = expected_ft_loss / 3.77 * 100
    print(f"  📊 预期Fourier loss占比: {expected_ratio:.1f}%")

filter_module.FTInfer.__init__ = patched_init

# 创建模型（会调用patched_init）
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

print()
print("="*80)
print("🚀 开始训练")
print("="*80)
print()

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_OPTIMIZED',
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
    
    # ✅ 启用数据增强
    mosaic=1.0,       # ✅ Mosaic拼接
    mixup=0.0,        # ⚠️ 暂时禁用
    translate=0.1,    # ✅ 平移
    scale=0.5,        # ✅ 缩放
    degrees=0.0,      # ⚠️ 旋转暂时禁用
    shear=0.0,        # ⚠️ 剪切暂时禁用
    flipud=0.0,       # ❌ 垂直翻转禁用
    fliplr=0.5,       # ✅ 水平翻转
    
    # HSV增强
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
print(f"  Baseline (YOLOv8n标准):                    0.719")
print(f"  results28 (低权重, 无数据增强):            0.712 (-1.0%)")
print(f"  results30 (优化权重 + 数据增强):           {mAP50:.4f}")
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
    print("  ✅ Fourier特征有效提升性能！")
    print("  ✅ 权重优化成功！")
    print()
    print("  🚀 下一步：")
    print("     1. 启用更多数据增强（degrees, shear）")
    print("     2. 尝试更长训练（150-200 epochs）")
    print("     3. 迁移到DualHead架构")
    print("="*80)
elif mAP50 > 0.712:
    print("="*80)
    print(f"✅ 改善！比results28好")
    print("="*80)
    print(f"  vs results28: +{mAP50 - 0.712:.4f}")
    print(f"  vs baseline:  {mAP50 - 0.719:.4f}")
    print()
    print("  数据增强和权重优化有帮助，接近baseline")
else:
    print("="*80)
    print("⚠️  性能未改善")
    print("="*80)
    print(f"  mAP50: {mAP50:.4f}")
    print()
    print("  可能原因：")
    print("  1. 权重太高导致训练不稳定")
    print("  2. 数据增强破坏了轮廓信息")
    print("  3. 需要更仔细的超参数调优")

print()
print("💡 提示：")
print("  - 查看训练日志中的Fourier loss占比")
print("  - 如果>15%，说明权重过高，降低到7-10%")
print("  - 如果<3%，说明权重仍然太低")
print()



