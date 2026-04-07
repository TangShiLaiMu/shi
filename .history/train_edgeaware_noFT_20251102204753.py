#!/usr/bin/env python3
"""
训练 EdgeAware-NoFT 模型
保留: OptimizedGSCNN_edge + EdgeFusion
移除: FourierFittingLayer + FTInfer

目的: 验证边缘特征融合是否有效，排除傅里叶分支的干扰
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练 EdgeAware-NoFT (无傅里叶分支)")
print("=" * 80)
print()
print("保留的模块:")
print("  ✅ OptimizedGSCNN_edge (26M参数) - 边缘特征提取")
print("  ✅ EdgeFusion (2.9M参数) - 边缘特征融合")
print()
print("移除的模块:")
print("  ❌ FourierFittingLayer (0.55M参数)")
print("  ❌ FTInfer头 (8K参数)")
print()
print("预期效果:")
print("  如果边缘融合有效 → mAP50应该 > YOLOv8n (0.36)")
print("  如果边缘融合无效 → mAP50应该 ≈ YOLOv8n (0.36)")
print("  如果边缘融合有害 → mAP50应该 < YOLOv8n (0.36)")
print("=" * 80)
print()

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # 不需要ft_coef
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数（与YOLOv8n保持一致）
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print("EdgeAware-Full (epoch 124):      mAP50 = 0.29  (严重过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
训练 EdgeAware-NoFT 模型
保留: OptimizedGSCNN_edge + EdgeFusion
移除: FourierFittingLayer + FTInfer

目的: 验证边缘特征融合是否有效，排除傅里叶分支的干扰
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练 EdgeAware-NoFT (无傅里叶分支)")
print("=" * 80)
print()
print("保留的模块:")
print("  ✅ OptimizedGSCNN_edge (26M参数) - 边缘特征提取")
print("  ✅ EdgeFusion (2.9M参数) - 边缘特征融合")
print()
print("移除的模块:")
print("  ❌ FourierFittingLayer (0.55M参数)")
print("  ❌ FTInfer头 (8K参数)")
print()
print("预期效果:")
print("  如果边缘融合有效 → mAP50应该 > YOLOv8n (0.36)")
print("  如果边缘融合无效 → mAP50应该 ≈ YOLOv8n (0.36)")
print("  如果边缘融合有害 → mAP50应该 < YOLOv8n (0.36)")
print("=" * 80)
print()

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # 不需要ft_coef
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数（与YOLOv8n保持一致）
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print("EdgeAware-Full (epoch 124):      mAP50 = 0.29  (严重过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
训练 EdgeAware-NoFT 模型
保留: OptimizedGSCNN_edge + EdgeFusion
移除: FourierFittingLayer + FTInfer

目的: 验证边缘特征融合是否有效，排除傅里叶分支的干扰
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练 EdgeAware-NoFT (无傅里叶分支)")
print("=" * 80)
print()
print("保留的模块:")
print("  ✅ OptimizedGSCNN_edge (26M参数) - 边缘特征提取")
print("  ✅ EdgeFusion (2.9M参数) - 边缘特征融合")
print()
print("移除的模块:")
print("  ❌ FourierFittingLayer (0.55M参数)")
print("  ❌ FTInfer头 (8K参数)")
print()
print("预期效果:")
print("  如果边缘融合有效 → mAP50应该 > YOLOv8n (0.36)")
print("  如果边缘融合无效 → mAP50应该 ≈ YOLOv8n (0.36)")
print("  如果边缘融合有害 → mAP50应该 < YOLOv8n (0.36)")
print("=" * 80)
print()

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # 不需要ft_coef
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数（与YOLOv8n保持一致）
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print("EdgeAware-Full (epoch 124):      mAP50 = 0.29  (严重过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

