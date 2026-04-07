#!/usr/bin/env python3
"""
训练 EdgeFourier 完全融合模型

融合特性:
1. 边缘特征: OptimizedGSCNN_edge + EdgeFusion
2. 傅里叶轮廓: 特征分离设计 (1x1卷积)
3. Results39配置: ft_num=6, ft_coef_weight=10.0

目标: mAP50-95 从 0.391 提升到 0.42+
"""
import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🎯 EdgeFourier 完全融合模型训练")
print("="*80)
print()
print("📦 架构组成:")
print("  [Backbone]")
print("    ├─ OptimizedGSCNN_edge: 边缘特征提取")
print("    ├─ YOLOv8n layers: 标准骨干网络")
print("    └─ EdgeFusion: 边缘特征融合")
print()
print("  [Head]")
print("    ├─ 标准Neck: 特征金字塔")
print("    ├─ 特征分离: 1x1卷积独立特征")
print("    ├─ Detect头: 边缘增强检测")
print("    └─ FTInfer头: 傅里叶轮廓预测")
print()
print("🎯 性能目标:")
print("  results39 (纯傅里叶): 0.391")
print("  融合目标: > 0.42 (+7%)")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeFourier-Fusion.yaml')

# 训练
results = model.train(
    # 数据
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    
    # 输出
    name='edge_fourier_fusion_final',
    project='runs/detect',
    exist_ok=True,
    
    # 学习率 (results39成功配置)
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 数据增强 (参考 train_yolov8n_fourier_SEPARATED.py)
    mosaic=1.0,        # 启用Mosaic增强
    mixup=0.0,         # 禁用Mixup
    translate=0.1,     # 平移增强
    scale=0.5,         # 尺度变化
    degrees=0.0,       # 禁用旋转 (保护傅里叶系数)
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,        # 水平翻转
    
    # HSV颜色增强
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    val=True,
    cache=False,
)

print("\n" + "="*80)
print("✅ 训练完成")
print("="*80)
print()

# 结果分析
try:
    mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)
    mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
    recall = results.results_dict.get('metrics/recall(B)', 0)
    precision = results.results_dict.get('metrics/precision(B)', 0)
    
    print("📊 最终性能:")
    print(f"  mAP50-95: {mAP50_95:.4f}")
    print(f"  mAP50:    {mAP50:.4f}")
    print(f"  Recall:   {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    print()
    
    print("📈 对比分析:")
    print(f"  results39 (纯傅里叶):    0.391")
    print(f"  当前 (边缘+傅里叶):      {mAP50_95:.4f}")
    
    if mAP50_95 > 0.391:
        improvement = (mAP50_95 - 0.391) / 0.391 * 100
        print(f"  提升: +{improvement:.1f}%")
        print()
        
        if mAP50_95 > 0.42:
            print("🎉🎉🎉 优秀! 超越目标!")
        elif mAP50_95 > 0.40:
            print("✅✅ 成功! 显著提升!")
        else:
            print("✅ 有改善!")
    else:
        print(f"  变化: {(mAP50_95-0.391)/0.391*100:.1f}%")
        print("  ⚠️  需要进一步调试")
        
except Exception as e:
    print(f"⚠️  无法获取最终指标: {e}")
    print("   请查看: runs/detect/edge_fourier_fusion_final/results.csv")

print()
print("="*80)
print("📁 结果位置: runs/detect/edge_fourier_fusion_final/")
print("="*80)
