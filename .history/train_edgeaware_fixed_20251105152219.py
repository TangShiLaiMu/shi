#!/usr/bin/env python3
"""
训练EdgeAware-FIXED模型（完整的边缘感知功能）

配置说明:
- EPOCHS: 最大训练轮数（默认100）
- BATCH: 批次大小（默认16）
- PATIENCE: 早停patience（默认20，表示20个epoch无提升则停止）
  
早停机制:
  当验证集mAP连续PATIENCE个epoch无提升时，自动停止训练
  可以避免过拟合，节省训练时间，保持最佳性能
  
修改patience值:
  - 快速测试: PATIENCE = 5-10
  - 标准训练: PATIENCE = 20 (推荐)
  - 长期训练: PATIENCE = 30-50
  - 禁用早停: PATIENCE = 0
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🚀 EdgeAware-FIXED 训练脚本")
print("=" * 80)
print()
print("模型特性:")
print("  ✅ OptimizedGSCNN_edge: 启用（边缘特征提取）")
print("  ✅ EdgeFusion: 启用（边缘特征融合）")
print("  ✅ FourierFittingLayer: 已移除（避免梯度断开）")
print("  ✅ FTInfer头: 已移除（单检测头架构）")
print("  ✅ 训练和验证时都生成边缘特征")
print("  ✅ 早停机制: 启用（避免过拟合）")
print("=" * 80)

# 清理缓存
print("\n🧹 清理缓存...")
cache_dirs = ['runs/detect/edgeaware_fixed', '__pycache__']
for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except Exception as e:
            print(f"⚠️  删除失败 {cache_dir}: {e}")

print("\n" + "=" * 80)
print("📦 加载模型...")
print("=" * 80)

from ultralytics import YOLO

# 加载EdgeAware-FIXED模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml', task='detect')

print("\n📊 模型摘要:")
total_params = sum(p.numel() for p in model.model.parameters())
trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
print(f"  总参数:     {total_params:,}")
print(f"  可训练参数: {trainable_params:,}")

# 检查关键模块
print("\n🔍 关键模块检查:")
has_gscnn = False
has_edge_fusion = False
has_fourier_fitting = False
has_ftinfer = False

for i, m in enumerate(model.model.model):
    module_name = m.__class__.__name__
    
    if module_name == 'OptimizedGSCNN_edge':
        has_gscnn = True
        print(f"  ✅ 层{i}: OptimizedGSCNN_edge（边缘特征提取）")
    
    elif module_name == 'EdgeFusion':
        has_edge_fusion = True
        print(f"  ✅ 层{i}: EdgeFusion（边缘特征融合）")
        print(f"      c1={m.c1}, edge_ch={m.edge_ch}, is_last_fusion={m.is_last_fusion}")
    
    elif module_name == 'FourierFittingLayer':
        has_fourier_fitting = True
        print(f"  ❌ 层{i}: FourierFittingLayer（应该已移除！）")
    
    elif module_name == 'FTInfer':
        has_ftinfer = True
        print(f"  ❌ 层{i}: FTInfer（应该已移除！）")
    
    elif module_name == 'Detect':
        print(f"  ✅ 层{i}: Detect（标准检测头）")

print("\n📋 配置验证:")
if has_gscnn:
    print("  ✅ OptimizedGSCNN_edge存在")
else:
    print("  ⚠️  OptimizedGSCNN_edge未找到（可能使用标准Conv）")

if has_edge_fusion:
    print("  ✅ EdgeFusion存在")
else:
    print("  ⚠️  EdgeFusion未找到")

if has_fourier_fitting:
    print("  ❌ FourierFittingLayer仍存在（应该移除）")
else:
    print("  ✅ FourierFittingLayer已移除")

if has_ftinfer:
    print("  ❌ FTInfer头仍存在（应该移除）")
else:
    print("  ✅ FTInfer头已移除")

# 检查是否应该继续
if has_fourier_fitting or has_ftinfer:
    print("\n⚠️  警告：检测到应该移除的模块")
    print("   建议检查配置文件：yolov8-EdgeAware-FIXED.yaml")
    response = input("\n是否继续训练？(y/n): ")
    if response.lower() != 'y':
        print("训练已取消")
        sys.exit(0)

print("\n" + "=" * 80)
print("🚀 开始训练...")
print("=" * 80)
print()

# 训练配置
EPOCHS = 100    # 完整训练轮数
BATCH = 16      # 批次大小
IMGSZ = 640     # 图像大小
PATIENCE = 20   # 早停patience（20个epoch无提升则停止）

print("训练配置:")
print(f"  Epochs:     {EPOCHS}")
print(f"  Batch:      {BATCH}")
print(f"  Image size: {IMGSZ}")
print(f"  Patience:   {PATIENCE} (早停机制)")
print()

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMGSZ,
    device=0,
    project='runs/detect',
    name='edgeaware_fixed',
    exist_ok=True,
    
    # 优化的训练参数
    lr0=0.01,           # 初始学习率
    lrf=0.01,           # 最终学习率因子
    warmup_epochs=3.0,  # 预热轮数
    momentum=0.937,     # 动量
    weight_decay=0.0005, # 权重衰减
    
    # 数据增强（标准设置）
    mosaic=1.0,      # mosaic增强
    mixup=0.0,       # mixup增强
    copy_paste=0.0,  # copy-paste增强
    degrees=0.0,     # 旋转角度
    translate=0.1,   # 平移
    scale=0.5,       # 缩放
    shear=0.0,       # 剪切
    perspective=0.0, # 透视变换
    flipud=0.0,      # 上下翻转
    fliplr=0.5,      # 左右翻转
    hsv_h=0.015,     # HSV-Hue增强
    hsv_s=0.7,       # HSV-Saturation增强
    hsv_v=0.4,       # HSV-Value增强
    
    # 早停机制
    patience=PATIENCE,  # 早停patience（N个epoch无mAP提升则停止）
    
    # 其他参数
    save=True,       # 保存检查点
    save_period=-1,  # 保存周期（-1表示只保存最后和最佳）
    plots=True,      # 生成图表
    verbose=True,    # 详细输出
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)

# 分析结果
best_metrics = results.results_dict
mAP50 = best_metrics.get('metrics/mAP50(B)', 0)
mAP50_95 = best_metrics.get('metrics/mAP50-95(B)', 0)
precision = best_metrics.get('metrics/precision(B)', 0)
recall = best_metrics.get('metrics/recall(B)', 0)

print(f"\n📊 最终结果:")
print(f"  mAP50:       {mAP50:.4f}")
print(f"  mAP50-95:    {mAP50_95:.4f}")
print(f"  Precision:   {precision:.4f}")
print(f"  Recall:      {recall:.4f}")

print("\n" + "=" * 80)
print("🔍 性能对比分析:")
print("=" * 80)
print("基线参考:")
print("  YOLOv8n（标准）:        mAP50 ≈ 0.35-0.45")
print("  EdgeAware-NoFT（禁用）: mAP50 ≈ 0.35-0.45")
print("  EdgeAware-FIXED（目标）:mAP50 ≈ 0.40-0.50")
print()
print(f"实际结果:")
print(f"  EdgeAware-FIXED（本次）:mAP50 = {mAP50:.4f}")

print("\n" + "=" * 80)
print("📈 结果评估:")
print("=" * 80)

if mAP50 > 0.45:
    print("  🎉 太好了！性能超出预期！")
    print("     边缘感知功能显著提升了检测性能")
    improvement = ((mAP50 - 0.40) / 0.40) * 100
    print(f"     相比基线提升约 {improvement:.1f}%")

elif mAP50 > 0.40:
    print("  ✅ 很好！达到预期性能目标")
    print("     边缘感知功能正常工作")
    improvement = ((mAP50 - 0.40) / 0.40) * 100
    print(f"     相比基线提升约 {improvement:.1f}%")

elif mAP50 > 0.30:
    print("  ✅ 不错！模型训练正常")
    print("     性能在合理范围内")
    if mAP50 < 0.40:
        print("\n  💡 提升建议:")
        print("     - 增加训练轮数")
        print("     - 调整学习率")
        print("     - 尝试不同的数据增强策略")

elif mAP50 > 0.10:
    print("  ⚠️  性能偏低，但模型在学习")
    print("\n  🔍 建议检查:")
    print("     1. 数据集质量和标注准确性")
    print("     2. 增加训练轮数（当前{EPOCHS}）")
    print("     3. 调整batch大小和学习率")
    print("     4. 检查边缘特征是否正常生成")
    print("\n  查看训练日志:")
    print("     应该看到:")
    print("     ✓ [OptimizedGSCNN_edge] 边缘特征已生成")
    print("     ✓ [EdgeFusion] 边缘融合成功")

elif mAP50 > 0.01:
    print("  ⚠️  mAP很低，需要深入检查")
    print("\n  🔍 可能的问题:")
    print("     1. 数据集路径或格式错误")
    print("     2. 类别数量不匹配")
    print("     3. 训练参数需要调整")
    print("     4. 边缘特征模块可能未正常工作")

else:
    print("  ❌ mAP接近0，存在严重问题！")
    print("\n  🔍 必须检查:")
    print("     1. ⚠️  数据集路径是否正确")
    print("     2. ⚠️  数据集标注格式是否正确（YOLO格式）")
    print("     3. ⚠️  类别数量是否匹配（nc=8）")
    print("     4. ⚠️  训练日志中是否有错误信息")
    print("\n  查看训练日志中是否有:")
    print("     - Batch不匹配警告")
    print("     - 边缘特征未生成的提示")
    print("     - 其他错误信息")

print("\n" + "=" * 80)
print("💾 模型保存位置:")
print("=" * 80)
print(f"  项目目录: runs/detect/edgeaware_fixed/")
print(f"  最佳模型: runs/detect/edgeaware_fixed/weights/best.pt")
print(f"  最终模型: runs/detect/edgeaware_fixed/weights/last.pt")

print("\n" + "=" * 80)
print("🔍 下一步:")
print("=" * 80)

if mAP50 > 0.30:
    print("  1. 使用最佳模型进行推理测试")
    print("     yolo predict model=runs/detect/edgeaware_fixed/weights/best.pt source=你的图片")
    print()
    print("  2. 在验证集上评估")
    print("     yolo val model=runs/detect/edgeaware_fixed/weights/best.pt data=你的数据.yaml")
    print()
    print("  3. 对比EdgeAware-NoFT（禁用）vs EdgeAware-FIXED（启用）")
else:
    print("  1. 检查训练日志和错误信息")
    print("  2. 验证数据集配置")
    print("  3. 尝试用较少epochs快速测试（如epochs=5）")

print("=" * 80)
print("\n训练完成！")
