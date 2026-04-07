#!/usr/bin/env python3
"""
使用纯净参数训练YOLOv8n
验证loss.py和tal.py修复是否成功
"""

from ultralytics import YOLO

print("=" * 80)
print("🧪 YOLOv8n测试（验证loss/tal修复）")
print("=" * 80)
print("\n目标: 验证官方loss.py和tal.py工作正常")
print("预期: Instances > 50, mAP50 > 0.1, cls_loss < 5000\n")

# 创建模型
model = YOLO('yolov8n.yaml')

# 训练
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='yolov8n_pure',
    project='runs/detect',
    exist_ok=True,
    
    # 完全禁用数据增强（纯净测试）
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
    
    # 使用预训练权重
    pretrained=True,
    
    # 确定性训练
    deterministic=True,
    seed=0,
    verbose=True,
)

print("\n" + "=" * 80)
print("📊 训练完成 - 检查结果")
print("=" * 80)

# 从results中提取关键指标（如果可用）
try:
    final_map50 = results.results_dict.get('metrics/mAP50(B)', 'N/A')
    final_map50_95 = results.results_dict.get('metrics/mAP50-95(B)', 'N/A')
    
    print(f"\n最终结果:")
    print(f"  mAP50: {final_map50}")
    print(f"  mAP50-95: {final_map50_95}")
except:
    print("\n结果已保存到: runs/detect/yolov8n_pure/")

print("\n✅ 如果:")
print("  - Instances > 50")
print("  - mAP50 > 0.1")
print("  - cls_loss初始 < 5000")
print("  → loss/tal修复成功！")

print("\n❌ 如果:")
print("  - Instances = 1-7")
print("  - mAP50 < 0.001")
print("  - cls_loss初始 > 20000")
print("  → 修复失败，请检查utils目录是否正确替换")

print("=" * 80)
