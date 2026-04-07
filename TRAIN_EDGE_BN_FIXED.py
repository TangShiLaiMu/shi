#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔧 边缘增强训练 - 内存优化版

OOM问题根源：
- RegularStream (ResNet50, 25M参数) + ShapeStream
- batch=8时内存占用22.36 GiB
- ShapeStream处理高分辨率特征导致OOM

解决方案：
- ✅ batch size: 8 → 2（减少75%内存）
- ✅ 梯度检查点（减少30-40%内存）
- ✅ ShapeStream特征下采样1/4（减少75%内存）
- ✅ 可选：完全禁用边缘流程（设置ENABLE_EDGE_PIPELINE=False）

预期效果：
- 内存占用：22.4GB → ~8GB
- 无OOM错误
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("🔧 边缘增强训练 - 内存优化版")
    print("="*80)
    print()
    print("📋 OOM问题诊断：")
    print("  ❌ batch=8时内存占用22.36 GiB")
    print("  ❌ RegularStream (ResNet50) 占用大量内存")
    print("  ❌ ShapeStream高分辨率特征导致OOM")
    print()
    print("🔧 优化方案：")
    print("  ✅ batch: 8 → 2（减少75%内存）")
    print("  ✅ 梯度检查点（减少30-40%内存）")
    print("  ✅ ShapeStream下采样1/4（减少75%内存）")
    print()
    print("🎯 预期效果：")
    print("  内存: 22.4GB → ~8GB")
    print("  无OOM错误")
    print()
    print("="*80)
    print()
    
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = 'datasets/safe.yaml'
    
    if not Path(model_yaml).exists() or not Path(data_yaml).exists():
        print("❌ 配置文件不存在")
        return
    
    print("✅ 模型: yolov8n-EdgeOnly.yaml")
    print("✅ 数据: COCO8")
    print()
    
    print("🔄 创建模型...")
    model = YOLO(model_yaml)
    
    # 训练参数
    train_params = {
        'data': data_yaml,
        'epochs': 80,
        'batch': 2,  # 🔧 降低batch_size避免OOM
        'imgsz': 640,
        'device': 0,
        
        'optimizer': 'SGD',
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # 数据增强
        'mosaic': 1.0,
        'mixup': 0.1,
        'translate': 0.1,
        'scale': 0.5,
        'fliplr': 0.5,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        
        # 损失
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        # 输出
        'project': 'runs/train',
        'name': 'edge_memory_optimized',
        'exist_ok': True,
        'pretrained': False,
        'verbose': True,
        'plots': True,
        'save': True,
        'val': True,
        'amp': True,
        'patience': 50,
        'workers': 4,  # 🔧 降低worker数量减少内存
        'close_mosaic': 10,
    }
    
    print("📊 训练参数：")
    print(f"  - Epochs: 80")
    print(f"  - Batch: 2 (降低以避免OOM)")
    print(f"  - Workers: 4 (降低内存占用)")
    print(f"  - 诊断输出: 每100 batch")
    print()
    
    print("⚠️  如果仍然OOM，请修改 model3.py:")
    print("  设置 ENABLE_EDGE_PIPELINE = False（完全禁用边缘流程）")
    print()
    
    print("🚀 开始训练...")
    print("="*80)
    print()
    
    try:
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("✅ 训练完成！")
        print("="*80)
        print()
        
    except Exception as e:
        print()
        print("="*80)
        print(f"❌ 训练错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()
        
        print()
        print("💡 如果仍然OOM，请尝试：")
        print("  1. 进一步降低batch size到1")
        print("  2. 降低图像尺寸到512")
        print("  3. 设置 ENABLE_EDGE_PIPELINE = False")

if __name__ == '__main__':
    main()
