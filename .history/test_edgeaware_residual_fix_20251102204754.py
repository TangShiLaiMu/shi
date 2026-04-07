#!/usr/bin/env python3
"""
测试EdgeFusion残差连接修复后的效果
关键修复：output = fused + self.residual(x)
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeFusion残差连接Bug修复测试")
print("=" * 80)
print()
print("🐛 发现的Bug:")
print("  位置: ultralytics/nn/modules/network/edge_fusion.py 第262行")
print()
print("  修复前:")
print("    output = fused + x * (1 - fusion_weight * 0.3)")
print("    → x被重复计算（fused已包含x，又加上0.97*x）")
print("    → 特征值爆炸 → 检测失败 → mAP50≈0")
print()
print("  修复后:")
print("    output = fused + self.residual(x)")
print("    → 标准残差连接，避免重复计算")
print("    → 特征值正常 → 检测应该恢复")
print()
print("=" * 80)
print()

# 清理缓存
print("🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_residual_fix', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速测试）")
print("=" * 80)
print()
print("预期结果:")
print("  如果修复成功: mAP50 应该 > 0.05（至少有一定检测能力）")
print("  如果仍然失败: mAP50 仍然 ≈ 0（需要进一步调查）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_residual_fix',
    exist_ok=True,
    
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    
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

best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.6f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 修复效果判断:")
print("=" * 80)

if mAP50 > 0.1:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.1)")
    print("   残差连接bug是主要问题")
    print("   EdgeFusion现在能正常工作了")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000031")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  提升: {mAP50/0.000031:.0f}x")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs查看最终性能")
    print("  2. 如果性能仍不如YOLOv8n，可以考虑:")
    print("     - 调整融合权重计算")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.1)")
    print("   残差连接bug是一个问题，但可能还有其他问题")
    print()
    print("可能的其他问题:")
    print("  1. 融合权重过小（当前0.1）")
    print("  2. weighted_edge被过度削弱（3次乘法）")
    print("  3. OptimizedGSCNN_edge特征不匹配")
    print()
    print("建议: 继续调查融合权重计算逻辑")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   残差连接不是唯一问题，需要深入调查")
    print()
    print("可能的其他问题:")
    print("  1. OptimizedGSCNN_edge输出特征有问题")
    print("  2. EdgeFusion的fusion层学不到有用信息")
    print("  3. 边缘特征与检测特征严重不兼容")
    print("  4. 数值稳定性问题（NaN或Inf）")
    print()
    print("建议: 添加详细的特征值检查和可视化")

print("=" * 80)

"""
测试EdgeFusion残差连接修复后的效果
关键修复：output = fused + self.residual(x)
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeFusion残差连接Bug修复测试")
print("=" * 80)
print()
print("🐛 发现的Bug:")
print("  位置: ultralytics/nn/modules/network/edge_fusion.py 第262行")
print()
print("  修复前:")
print("    output = fused + x * (1 - fusion_weight * 0.3)")
print("    → x被重复计算（fused已包含x，又加上0.97*x）")
print("    → 特征值爆炸 → 检测失败 → mAP50≈0")
print()
print("  修复后:")
print("    output = fused + self.residual(x)")
print("    → 标准残差连接，避免重复计算")
print("    → 特征值正常 → 检测应该恢复")
print()
print("=" * 80)
print()

# 清理缓存
print("🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_residual_fix', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速测试）")
print("=" * 80)
print()
print("预期结果:")
print("  如果修复成功: mAP50 应该 > 0.05（至少有一定检测能力）")
print("  如果仍然失败: mAP50 仍然 ≈ 0（需要进一步调查）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_residual_fix',
    exist_ok=True,
    
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    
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

best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.6f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 修复效果判断:")
print("=" * 80)

if mAP50 > 0.1:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.1)")
    print("   残差连接bug是主要问题")
    print("   EdgeFusion现在能正常工作了")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000031")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  提升: {mAP50/0.000031:.0f}x")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs查看最终性能")
    print("  2. 如果性能仍不如YOLOv8n，可以考虑:")
    print("     - 调整融合权重计算")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.1)")
    print("   残差连接bug是一个问题，但可能还有其他问题")
    print()
    print("可能的其他问题:")
    print("  1. 融合权重过小（当前0.1）")
    print("  2. weighted_edge被过度削弱（3次乘法）")
    print("  3. OptimizedGSCNN_edge特征不匹配")
    print()
    print("建议: 继续调查融合权重计算逻辑")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   残差连接不是唯一问题，需要深入调查")
    print()
    print("可能的其他问题:")
    print("  1. OptimizedGSCNN_edge输出特征有问题")
    print("  2. EdgeFusion的fusion层学不到有用信息")
    print("  3. 边缘特征与检测特征严重不兼容")
    print("  4. 数值稳定性问题（NaN或Inf）")
    print()
    print("建议: 添加详细的特征值检查和可视化")

print("=" * 80)

"""
测试EdgeFusion残差连接修复后的效果
关键修复：output = fused + self.residual(x)
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🔧 EdgeFusion残差连接Bug修复测试")
print("=" * 80)
print()
print("🐛 发现的Bug:")
print("  位置: ultralytics/nn/modules/network/edge_fusion.py 第262行")
print()
print("  修复前:")
print("    output = fused + x * (1 - fusion_weight * 0.3)")
print("    → x被重复计算（fused已包含x，又加上0.97*x）")
print("    → 特征值爆炸 → 检测失败 → mAP50≈0")
print()
print("  修复后:")
print("    output = fused + self.residual(x)")
print("    → 标准残差连接，避免重复计算")
print("    → 特征值正常 → 检测应该恢复")
print()
print("=" * 80)
print()

# 清理缓存
print("🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_residual_fix', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

# 重新加载模型
print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速测试）")
print("=" * 80)
print()
print("预期结果:")
print("  如果修复成功: mAP50 应该 > 0.05（至少有一定检测能力）")
print("  如果仍然失败: mAP50 仍然 ≈ 0（需要进一步调查）")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_residual_fix',
    exist_ok=True,
    
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    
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

best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)

print(f"\n📊 关键指标:")
print(f"  mAP50:     {mAP50:.6f}")
print(f"  Precision: {best_metrics.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {best_metrics.get('metrics/recall(B)', 0):.4f}")

print("\n" + "=" * 80)
print("🔍 修复效果判断:")
print("=" * 80)

if mAP50 > 0.1:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (>0.1)")
    print("   残差连接bug是主要问题")
    print("   EdgeFusion现在能正常工作了")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000031")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  提升: {mAP50/0.000031:.0f}x")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs查看最终性能")
    print("  2. 如果性能仍不如YOLOv8n，可以考虑:")
    print("     - 调整融合权重计算")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.1)")
    print("   残差连接bug是一个问题，但可能还有其他问题")
    print()
    print("可能的其他问题:")
    print("  1. 融合权重过小（当前0.1）")
    print("  2. weighted_edge被过度削弱（3次乘法）")
    print("  3. OptimizedGSCNN_edge特征不匹配")
    print()
    print("建议: 继续调查融合权重计算逻辑")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   残差连接不是唯一问题，需要深入调查")
    print()
    print("可能的其他问题:")
    print("  1. OptimizedGSCNN_edge输出特征有问题")
    print("  2. EdgeFusion的fusion层学不到有用信息")
    print("  3. 边缘特征与检测特征严重不兼容")
    print("  4. 数值稳定性问题（NaN或Inf）")
    print()
    print("建议: 添加详细的特征值检查和可视化")

print("=" * 80)

