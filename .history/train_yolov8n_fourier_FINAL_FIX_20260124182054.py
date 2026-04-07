#!/usr/bin/env python3
"""
🎯 YOLOv8n + Fourier 最终修复版训练

关键修复：
  1. ✅ 添加Tanh激活函数约束FTInfer输出到[-1, 1]
  2. ✅ 修复actual_term未定义bug
  3. ✅ 使用真实轮廓.ft文件（18维）
  4. ✅ 完全禁用数据增强
  5. ✅ Separated架构（特征分离）

问题分析：
  results18: mAP50=0.639 (-11%) ❌
  
  核心问题：
    - 预测范围: [-5.590, 4.414]  ← 无约束！
    - 目标范围: [-0.256, 0.182]  ← 归一化
    - 相差10倍+，无法学习！
  
  解决方案：
    - 添加torch.tanh()约束输出到[-1, 1]
    - 与归一化的真实轮廓数值范围匹配

预期性能：
  YOLOv8n baseline: 0.719
  + 傅里叶(真实轮廓+Tanh): 0.75-0.80+ 🚀
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🎯 YOLOv8n + Fourier 最终修复版")
print("="*80)
print()
print("🔧 关键修复:")
print("  1. ✅ 添加Tanh激活函数（FTInfer输出约束到[-1, 1]）")
print("  2. ✅ 修复actual_term未定义bug")
print("  3. ✅ 使用真实轮廓.ft文件（18维）")
print("  4. ✅ 完全禁用数据增强")
print("  5. ✅ Separated架构（特征分离）")
print()
print("📊 问题分析（results18）:")
print("  - 预测范围: [-5.590, 4.414]  ← 无约束，太大！")
print("  - 目标范围: [-0.256, 0.182]  ← 归一化")
print("  - mAP50: 0.639 (-11%)        ← 因数值不匹配")
print()
print("✅ 修复后预期:")
print("  - 预测范围: [-1.0, 1.0]      ← Tanh约束")
print("  - 目标范围: [-0.256, 0.182]  ← 归一化")
print("  - mAP50: 0.75-0.80+          ← 数值匹配！🚀")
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
    name='yolov8n_fourier_FINAL_FIX',
    project='runs/detect',
    exist_ok=True,
    
    # 学习率
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重（检测头）
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 🔥 完全禁用所有数据增强（保护ft_coeffs）
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    cache=False,
)

print("\n" + "="*80)
print("✅ 训练完成！")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)

print("📊 性能对比:")
print(f"  Baseline:")
print(f"    YOLOv8n标准:                      0.719")
print()
print(f"  之前的实验:")
print(f"    results18 (无Tanh):               0.639 (-11%) ❌")
print()
print(f"  当前实验 (有Tanh):")
print(f"    mAP50:                            {mAP50:.4f}")
print(f"    mAP50-95:                         {mAP50_95:.4f}")
print()

if mAP50 > 0.719:
    improvement = (mAP50 - 0.719) / 0.719 * 100
    print("🎉🎉🎉 成功！超越baseline！")
    print(f"   提升: +{improvement:.1f}%")
    print("   ✅ Tanh约束 + 真实轮廓 = 成功！")
elif mAP50 > 0.65:
    print("✅ 显著改善（vs results18: 0.639）")
    print(f"   提升: +{(mAP50-0.639)/0.639*100:.1f}%")
    print("   ✅ Tanh约束有效！")
else:
    print("⚠️  仍需进一步优化")

print("="*80)

