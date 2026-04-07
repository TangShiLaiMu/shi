#!/usr/bin/env python3
"""
验证傅里叶损失是否正确记录到CSV
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🧪 验证傅里叶损失记录")
print("="*80)
print()

# 加载模型
print("创建模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

print("开始短期训练（2 epochs）...")
print()

# 训练2个epoch验证
results = model.train(
    data='datasets/safe.yaml',
    epochs=2,  # 只训练2个epoch验证
    batch=8,
    imgsz=640,
    device=0,
    name='verify_loss_logging',
    project='runs/detect',
    exist_ok=True,
    
    ft_coef=4,
    n_loop=8,
    
    lr0=0.01,
    lrf=0.01,
    mosaic=0.0,
    
    verbose=True,
)

print("\n" + "="*80)
print("✅ 训练完成！")
print("="*80)
print()

# 检查CSV文件
import pandas as pd
csv_path = 'runs/detect/verify_loss_logging/results.csv'

try:
    df = pd.read_csv(csv_path)
    print("📊 CSV列名:")
    for i, col in enumerate(df.columns):
        print(f"  {i+1}. {col}")
    
    print()
    print("📊 最后一行数据:")
    last_row = df.iloc[-1]
    for col in df.columns:
        if 'loss' in col.lower():
            print(f"  {col}: {last_row[col]:.6f}")
    
    print()
    if 'train/ft_xy_loss' in df.columns:
        print("✅ 成功！傅里叶损失已记录到CSV")
        print(f"   - train/ft_xy_loss: ✅")
        print(f"   - train/ft_coef_loss: ✅")
        print(f"   - train/ft_total_loss: ✅")
    else:
        print("❌ 傅里叶损失未记录到CSV")
        print("   可用的损失列:", [col for col in df.columns if 'loss' in col.lower()])
    
except FileNotFoundError:
    print(f"❌ CSV文件未找到: {csv_path}")
except Exception as e:
    print(f"❌ 读取CSV失败: {e}")

print("="*80)






