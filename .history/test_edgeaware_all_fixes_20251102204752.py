#!/usr/bin/env python3
"""
EdgeAware-NoFT 完整修复测试
包含所有4个关键修复
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🎯 EdgeAware-NoFT 完整修复验证")
print("=" * 80)
print()
print("已修复的4个关键Bug:")
print("  ✅ Bug #1: OptimizedGSCNN_edge验证时不生成特征 (model3.py:148)")
print("  ✅ Bug #2: fourier_edge_generator dtype不匹配 (fourier_edge_generator.py:381)")
print("  ✅ Bug #3: EdgeFusion残差连接重复计算x (edge_fusion.py:262)")
print("  ✅ Bug #4: 边缘特征过度削弱(5.8%) + output.max爆炸(21.3) (edge_fusion.py:250-263)")
print()
print("核心修复:")
print("  1. 移除fusion_weight削弱 → 边缘贡献从5.8%提升到30-50%")
print("  2. 加权残差(×0.3) → output.max从21.3降低到<15")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_all_fixes', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速验证）")
print("=" * 80)
print()
print("预期效果:")
print("  如果修复成功:")
print("    - 边缘贡献比: 5.8% → 30-50%")
print("    - output.max: 21.3 → <15")
print("    - mAP50: 0.000029 → >0.10")
print()
print("  如果仍然失败:")
print("    - 说明OptimizedGSCNN_edge本身输出就有问题")
print("    - 需要考虑EdgeAware-Lite方案")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_all_fixes',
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

if mAP50 > 0.20:
    print(f"🎉 修复非常成功！mAP50 = {mAP50:.4f} (>0.20)")
    print("   EdgeFusion现在能有效利用边缘特征了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    if mAP50 > 0.358:
        print("🎉🎉 EdgeAware超过了YOLOv8n！边缘特征确实有效！")
    else:
        print("⚠️  仍不如YOLOv8n，但至少能正常工作了")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs")
    print("  2. 如果想进一步提升，可以调整edge_attention")
    
elif mAP50 > 0.10:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (0.10-0.20)")
    print("   EdgeFusion基本正常工作了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    print("🎯 下一步:")
    print("  1. 继续训练到20 epochs观察最终效果")
    print("  2. 如果不如YOLOv8n，考虑:")
    print("     - 进一步增强边缘特征权重")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.10)")
    print("   修复有一定效果，但不够理想")
    print()
    print("可能的原因:")
    print("  1. 边缘特征仍然太弱（需要进一步增强）")
    print("  2. OptimizedGSCNN_edge输出质量不高")
    print("  3. 数据量不足（27M参数 vs 4.8K图片）")
    print()
    print("建议:")
    print("  - 尝试更大的残差权重（0.3 → 0.5）")
    print("  - 或考虑EdgeAware-Lite方案")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   问题可能不在EdgeFusion，而在OptimizedGSCNN_edge")
    print()
    print("可能的原因:")
    print("  1. OptimizedGSCNN_edge输出的边缘特征质量很差")
    print("  2. ResNet50特征与YOLOv8完全不兼容")
    print("  3. 26M参数严重过拟合")
    print()
    print("建议:")
    print("  - 检查OptimizedGSCNN_edge的输出")
    print("  - 或使用EdgeAware-Lite方案（移除重量级模块）")

print("=" * 80)

"""
EdgeAware-NoFT 完整修复测试
包含所有4个关键修复
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🎯 EdgeAware-NoFT 完整修复验证")
print("=" * 80)
print()
print("已修复的4个关键Bug:")
print("  ✅ Bug #1: OptimizedGSCNN_edge验证时不生成特征 (model3.py:148)")
print("  ✅ Bug #2: fourier_edge_generator dtype不匹配 (fourier_edge_generator.py:381)")
print("  ✅ Bug #3: EdgeFusion残差连接重复计算x (edge_fusion.py:262)")
print("  ✅ Bug #4: 边缘特征过度削弱(5.8%) + output.max爆炸(21.3) (edge_fusion.py:250-263)")
print()
print("核心修复:")
print("  1. 移除fusion_weight削弱 → 边缘贡献从5.8%提升到30-50%")
print("  2. 加权残差(×0.3) → output.max从21.3降低到<15")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_all_fixes', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速验证）")
print("=" * 80)
print()
print("预期效果:")
print("  如果修复成功:")
print("    - 边缘贡献比: 5.8% → 30-50%")
print("    - output.max: 21.3 → <15")
print("    - mAP50: 0.000029 → >0.10")
print()
print("  如果仍然失败:")
print("    - 说明OptimizedGSCNN_edge本身输出就有问题")
print("    - 需要考虑EdgeAware-Lite方案")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_all_fixes',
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

if mAP50 > 0.20:
    print(f"🎉 修复非常成功！mAP50 = {mAP50:.4f} (>0.20)")
    print("   EdgeFusion现在能有效利用边缘特征了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    if mAP50 > 0.358:
        print("🎉🎉 EdgeAware超过了YOLOv8n！边缘特征确实有效！")
    else:
        print("⚠️  仍不如YOLOv8n，但至少能正常工作了")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs")
    print("  2. 如果想进一步提升，可以调整edge_attention")
    
elif mAP50 > 0.10:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (0.10-0.20)")
    print("   EdgeFusion基本正常工作了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    print("🎯 下一步:")
    print("  1. 继续训练到20 epochs观察最终效果")
    print("  2. 如果不如YOLOv8n，考虑:")
    print("     - 进一步增强边缘特征权重")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.10)")
    print("   修复有一定效果，但不够理想")
    print()
    print("可能的原因:")
    print("  1. 边缘特征仍然太弱（需要进一步增强）")
    print("  2. OptimizedGSCNN_edge输出质量不高")
    print("  3. 数据量不足（27M参数 vs 4.8K图片）")
    print()
    print("建议:")
    print("  - 尝试更大的残差权重（0.3 → 0.5）")
    print("  - 或考虑EdgeAware-Lite方案")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   问题可能不在EdgeFusion，而在OptimizedGSCNN_edge")
    print()
    print("可能的原因:")
    print("  1. OptimizedGSCNN_edge输出的边缘特征质量很差")
    print("  2. ResNet50特征与YOLOv8完全不兼容")
    print("  3. 26M参数严重过拟合")
    print()
    print("建议:")
    print("  - 检查OptimizedGSCNN_edge的输出")
    print("  - 或使用EdgeAware-Lite方案（移除重量级模块）")

print("=" * 80)

"""
EdgeAware-NoFT 完整修复测试
包含所有4个关键修复
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🎯 EdgeAware-NoFT 完整修复验证")
print("=" * 80)
print()
print("已修复的4个关键Bug:")
print("  ✅ Bug #1: OptimizedGSCNN_edge验证时不生成特征 (model3.py:148)")
print("  ✅ Bug #2: fourier_edge_generator dtype不匹配 (fourier_edge_generator.py:381)")
print("  ✅ Bug #3: EdgeFusion残差连接重复计算x (edge_fusion.py:262)")
print("  ✅ Bug #4: 边缘特征过度削弱(5.8%) + output.max爆炸(21.3) (edge_fusion.py:250-263)")
print()
print("核心修复:")
print("  1. 移除fusion_weight削弱 → 边缘贡献从5.8%提升到30-50%")
print("  2. 加权残差(×0.3) → output.max从21.3降低到<15")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
for cache_dir in ['runs/detect/edgeaware_all_fixes', '__pycache__']:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except:
            pass

from ultralytics import YOLO

print("\n📊 加载EdgeAware-NoFT模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")

print("\n" + "=" * 80)
print("🚀 开始训练（5 epochs快速验证）")
print("=" * 80)
print()
print("预期效果:")
print("  如果修复成功:")
print("    - 边缘贡献比: 5.8% → 30-50%")
print("    - output.max: 21.3 → <15")
print("    - mAP50: 0.000029 → >0.10")
print()
print("  如果仍然失败:")
print("    - 说明OptimizedGSCNN_edge本身输出就有问题")
print("    - 需要考虑EdgeAware-Lite方案")
print("=" * 80)

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_all_fixes',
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

if mAP50 > 0.20:
    print(f"🎉 修复非常成功！mAP50 = {mAP50:.4f} (>0.20)")
    print("   EdgeFusion现在能有效利用边缘特征了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    if mAP50 > 0.358:
        print("🎉🎉 EdgeAware超过了YOLOv8n！边缘特征确实有效！")
    else:
        print("⚠️  仍不如YOLOv8n，但至少能正常工作了")
    print()
    print("🎯 下一步:")
    print("  1. 完整训练20 epochs")
    print("  2. 如果想进一步提升，可以调整edge_attention")
    
elif mAP50 > 0.10:
    print(f"✅ 修复成功！mAP50 = {mAP50:.4f} (0.10-0.20)")
    print("   EdgeFusion基本正常工作了")
    print(f"   提升: {mAP50/0.000029:.0f}x")
    print()
    print("📊 对比:")
    print(f"  修复前: mAP50 = 0.000029")
    print(f"  修复后: mAP50 = {mAP50:.4f}")
    print(f"  YOLOv8n (Epoch 5): mAP50 = 0.358")
    print()
    print("🎯 下一步:")
    print("  1. 继续训练到20 epochs观察最终效果")
    print("  2. 如果不如YOLOv8n，考虑:")
    print("     - 进一步增强边缘特征权重")
    print("     - 简化OptimizedGSCNN_edge")
    
elif mAP50 > 0.01:
    print(f"⚠️  部分修复: mAP50 = {mAP50:.4f} (0.01-0.10)")
    print("   修复有一定效果，但不够理想")
    print()
    print("可能的原因:")
    print("  1. 边缘特征仍然太弱（需要进一步增强）")
    print("  2. OptimizedGSCNN_edge输出质量不高")
    print("  3. 数据量不足（27M参数 vs 4.8K图片）")
    print()
    print("建议:")
    print("  - 尝试更大的残差权重（0.3 → 0.5）")
    print("  - 或考虑EdgeAware-Lite方案")
    
else:
    print(f"❌ 修复效果不明显: mAP50 = {mAP50:.6f} (<0.01)")
    print("   问题可能不在EdgeFusion，而在OptimizedGSCNN_edge")
    print()
    print("可能的原因:")
    print("  1. OptimizedGSCNN_edge输出的边缘特征质量很差")
    print("  2. ResNet50特征与YOLOv8完全不兼容")
    print("  3. 26M参数严重过拟合")
    print()
    print("建议:")
    print("  - 检查OptimizedGSCNN_edge的输出")
    print("  - 或使用EdgeAware-Lite方案（移除重量级模块）")

print("=" * 80)

