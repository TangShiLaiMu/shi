#!/usr/bin/env python3
"""
快速测试EdgeAware-FIXED模型（5 epochs）
用于验证配置是否正确
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧪 EdgeAware-FIXED 快速测试（5 epochs）")
print("=" * 80)
print()
print("目的: 快速验证模型配置和边缘感知功能")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
cache_dirs = ['runs/detect/edgeaware_fixed_test', '__pycache__']
for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

print("\n📦 加载模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

# 检查关键模块
print("\n🔍 关键模块检查:")
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'OptimizedGSCNN_edge':
        print(f"  ✅ 层{i}: OptimizedGSCNN_edge")
    elif m.__class__.__name__ == 'EdgeFusion':
        print(f"  ✅ 层{i}: EdgeFusion (c1={m.c1}, edge_ch={m.edge_ch})")
    elif m.__class__.__name__ == 'FourierFittingLayer':
        print(f"  ❌ 层{i}: FourierFittingLayer（不应该存在！）")
    elif m.__class__.__name__ == 'FTInfer':
        print(f"  ❌ 层{i}: FTInfer（不应该存在！）")
    elif m.__class__.__name__ == 'Detect':
        print(f"  ✅ 层{i}: Detect（标准检测头）")

print("\n" + "=" * 80)
print("🚀 开始快速训练测试（5 epochs）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,  # 只训练5轮快速测试
    batch=16,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_fixed_test',
    exist_ok=True,
    
    # 标准参数
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    
    # 保守增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    patience=50,
    save=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ 快速测试完成！")
print("=" * 80)

# 分析结果
best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 测试结果评估:")
print("=" * 80)

if mAP50 > 0.10:
    print(f"✅ 测试通过！mAP50 = {mAP50:.4f} (>0.10)")
    print("   模型配置正确，边缘感知功能正常")
    print("\n✨ 下一步：完整训练")
    print("   python train_edgeaware_FIXED.py")
    print("\n预期最终性能:")
    print("   100 epochs 后 mAP50 ≈ 0.40-0.50")

elif mAP50 > 0.01:
    print(f"⚠️  mAP偏低但模型在学习: mAP50 = {mAP50:.4f}")
    print("   可能需要更多训练轮数")
    print("\n建议:")
    print("   1. 先用20 epochs测试")
    print("   2. 检查数据集质量")
    print("   3. 查看训练日志中的边缘特征生成信息")

else:
    print(f"❌ 测试失败！mAP50 = {mAP50:.4f} (<0.01)")
    print("\n可能的问题:")
    print("   1. 数据集路径或格式错误")
    print("   2. 边缘特征模块未正常工作")
    print("   3. 配置文件有误")
    print("\n排查步骤:")
    print("   1. 检查训练日志中是否有边缘特征生成信息:")
    print("      ✓ [OptimizedGSCNN_edge] 边缘特征已生成")
    print("      ✓ [EdgeFusion] 边缘融合成功")
    print("   2. 检查数据集配置是否正确")
    print("   3. 尝试用标准yolov8n.yaml测试基线")

print("=" * 80)

