#!/usr/bin/env python3
"""
测试augment修复 - 验证RandomPerspective早期返回是否有效
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🧪 测试 RandomPerspective 早期返回修复")
print("="*80)
print()
print("✅ 修复内容:")
print("  - 当所有几何变换参数为0时，RandomPerspective直接返回")
print("  - 不执行任何bbox筛选或ft_coeffs修正")
print()
print("预期结果: 不应该看到 '⚠️ [RandomPerspective] 修正ft_coeffs' 警告")
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 只训练1个epoch测试
results = model.train(
    data='datasets/safe.yaml',
    epochs=1,
    batch=8,
    imgsz=640,
    device=0,
    name='test_augment_fix',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 完全禁用几何变换
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,
    
    # 禁用mosaic/mixup（简化测试）
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    
    # 其他
    verbose=True,
    cache=False,
)

print("\n" + "="*80)
print("✅ 测试完成！")
print("   请检查上面的输出中是否还有 '⚠️ [RandomPerspective] 修正ft_coeffs' 警告")
print("="*80)





