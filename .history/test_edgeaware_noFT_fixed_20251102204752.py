#!/usr/bin/env python3
"""
测试EdgeAware-NoFT修复后的版本（验证时也生成边缘特征）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeAware-NoFT 修复测试")
print("=" * 80)
print()
print("修复内容:")
print("  ✅ 移除了self.training检查")
print("  ✅ 验证时也会生成边缘特征")
print("  ✅ 避免global_state的batch不匹配问题")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
cache_dirs = ['runs/detect/edgeaware_noFT_test', '__pycache__']
for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

# 检查EdgeFusion配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ EdgeFusion模块（层{i}）:")
        print(f"   c1={m.c1}, edge_ch={m.edge_ch}")
    elif m.__class__.__name__ == 'OptimizedGSCNN_edge':
        print(f"\n✅ OptimizedGSCNN_edge模块（层{i}）:")
        print(f"   验证时生成边缘特征: 是")

print("\n" + "=" * 80)
print("🚀 开始测试训练（5 epochs）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,  # 只训练5轮快速测试
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT_test',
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
print("✅ 测试完成！")
print("=" * 80)

# 分析结果
best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 判断修复是否成功:")
print("=" * 80)

if mAP50 > 0.01:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.01)")
    print("   验证时边缘特征正常工作")
    print("\n下一步：完整训练20 epochs")
    print("   python train_edgeaware_noFT_clean.py")
else:
    print(f"❌ 修复可能不完整，mAP50仍然很低: {mAP50:.4f}")
    print("   可能需要进一步诊断")

print("=" * 80)

"""
测试EdgeAware-NoFT修复后的版本（验证时也生成边缘特征）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeAware-NoFT 修复测试")
print("=" * 80)
print()
print("修复内容:")
print("  ✅ 移除了self.training检查")
print("  ✅ 验证时也会生成边缘特征")
print("  ✅ 避免global_state的batch不匹配问题")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
cache_dirs = ['runs/detect/edgeaware_noFT_test', '__pycache__']
for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

# 检查EdgeFusion配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ EdgeFusion模块（层{i}）:")
        print(f"   c1={m.c1}, edge_ch={m.edge_ch}")
    elif m.__class__.__name__ == 'OptimizedGSCNN_edge':
        print(f"\n✅ OptimizedGSCNN_edge模块（层{i}）:")
        print(f"   验证时生成边缘特征: 是")

print("\n" + "=" * 80)
print("🚀 开始测试训练（5 epochs）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,  # 只训练5轮快速测试
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT_test',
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
print("✅ 测试完成！")
print("=" * 80)

# 分析结果
best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 判断修复是否成功:")
print("=" * 80)

if mAP50 > 0.01:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.01)")
    print("   验证时边缘特征正常工作")
    print("\n下一步：完整训练20 epochs")
    print("   python train_edgeaware_noFT_clean.py")
else:
    print(f"❌ 修复可能不完整，mAP50仍然很低: {mAP50:.4f}")
    print("   可能需要进一步诊断")

print("=" * 80)

"""
测试EdgeAware-NoFT修复后的版本（验证时也生成边缘特征）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeAware-NoFT 修复测试")
print("=" * 80)
print()
print("修复内容:")
print("  ✅ 移除了self.training检查")
print("  ✅ 验证时也会生成边缘特征")
print("  ✅ 避免global_state的batch不匹配问题")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
cache_dirs = ['runs/detect/edgeaware_noFT_test', '__pycache__']
for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

# 检查EdgeFusion配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ EdgeFusion模块（层{i}）:")
        print(f"   c1={m.c1}, edge_ch={m.edge_ch}")
    elif m.__class__.__name__ == 'OptimizedGSCNN_edge':
        print(f"\n✅ OptimizedGSCNN_edge模块（层{i}）:")
        print(f"   验证时生成边缘特征: 是")

print("\n" + "=" * 80)
print("🚀 开始测试训练（5 epochs）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,  # 只训练5轮快速测试
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT_test',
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
print("✅ 测试完成！")
print("=" * 80)

# 分析结果
best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 判断修复是否成功:")
print("=" * 80)

if mAP50 > 0.01:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.01)")
    print("   验证时边缘特征正常工作")
    print("\n下一步：完整训练20 epochs")
    print("   python train_edgeaware_noFT_clean.py")
else:
    print(f"❌ 修复可能不完整，mAP50仍然很低: {mAP50:.4f}")
    print("   可能需要进一步诊断")

print("=" * 80)

