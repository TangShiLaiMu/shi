#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (完整版损失函数)

基于YOLOv5-FT的完整功能：
✅ loop_loss - 旋转不变性
✅ cm归一化 - 高低频权重
✅ ftloss_coef_cm - 分段损失
✅ [w,w,h,h] anchor系数
✅ TAL匹配同步
✅ 梯度停止可选（当前关闭）
✅ PPE优化支持
✅ 完整调试信息

预期性能：
  YOLOv8n标准:    0.719 (已验证)
  YOLOv8n + FT:   0.75-0.82 (预期)
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (完整版)")
print("="*80)
print()
print("📋 完整功能列表:")
print("  ✅ loop_loss - 旋转不变性匹配")
print("  ✅ cm归一化 - 高低频权重调整")
print("  ✅ ftloss_coef_cm - 分段损失计算")
print("  ✅ [w,w,h,h] Anchor系数构造")
print("  ✅ TAL匹配同步 - 与Detect相同正样本")
print("  ✅ 梯度停止可选 - 当前关闭，让FTInfer学习")
print("  ✅ PPE优化支持")
print("  ✅ 完整调试信息")
print()
print("📊 性能预期:")
print("  YOLOv8n标准:         0.719 (results11)")
print("  EdgeGuided傅里叶提升: +19% (已验证)")
print("  YOLOv8n + 傅里叶:    0.75-0.82 (预期)")
print()
print("="*80)
print()

# 创建模型
print("创建模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

print("开始训练...")
print()

# 训练参数
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_COMPLETE',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数（将从FTInfer头自动读取）
    ft_coef=4,
    n_loop=8,
    # use_gradient_stop 已在损失函数中设置为False（默认值）
    
    # 标准训练参数（与results11一致）
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 数据增强（与results11一致）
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
print(f"  YOLOv8n标准:                  0.719 (results11)")
print(f"  EdgeGuided (无FT):            0.513 (results10)")
print(f"  EdgeGuided + FT:              0.612 (results3)")
print(f"  YOLOv8n + FT (旧版, stop=True): 0.630 (results12)")
print(f"  YOLOv8n + FT (完整版):         {mAP50:.4f} (results13)")
print()

# 评估
baseline = 0.719
if mAP50 > baseline:
    improvement = (mAP50 - baseline) / baseline * 100
    abs_improvement = mAP50 - baseline
    print("="*80)
    print(f"🎉 成功！超越YOLOv8n标准")
    print("="*80)
    print(f"  绝对提升: +{abs_improvement:.3f} (+{improvement:.1f}%)")
    print(f"  ✅ 傅里叶功能在标准架构上有效！")
    print(f"  ✅ 完整版损失函数工作正常！")
    print(f"  ✅ 梯度停止关闭是正确的！")
    print("="*80)
elif mAP50 > 0.630:
    improvement = (mAP50 - 0.630) / 0.630 * 100
    print("="*80)
    print(f"✅ 改善！比旧版好")
    print("="*80)
    print(f"  相比旧版提升: +{improvement:.1f}%")
    print(f"  ⚠️  但仍未超越YOLOv8n标准 (0.719)")
    print(f"  → 可能需要进一步调优")
    print("="*80)
else:
    print("="*80)
    print("⚠️  性能未达预期")
    print("="*80)
    print("  可能原因:")
    print("  1. 梯度冲突（特征完全共享）")
    print("  2. 损失权重不合适")
    print("  3. 需要特征分离")
    print("="*80)

print()

