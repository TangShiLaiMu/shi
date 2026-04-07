#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔍 边缘增强训练 - 详细诊断版

目的：在训练过程中添加详细的print来追踪数值问题

修改内容：
1. 在EdgeFusion关键步骤添加print
2. 在GSCNN添加print
3. 追踪特征范围、梯度、异常值

使用方法：
1. 修改model3.py，在forward中添加print
2. 使用EdgeFusionDebug替代EdgeFusion
3. 运行此脚本观察输出
"""

import os
import warnings
from pathlib import Path

# 设置环境变量
os.environ['DISABLE_FOURIER_GENERATION'] = '1'

warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("🔍 边缘增强训练 - 详细诊断版")
    print("="*80)
    print()
    print("📋 诊断内容：")
    print("  1. EdgeFusion每一步的数值范围")
    print("  2. 是否存在NaN/Inf")
    print("  3. 梯度信息")
    print("  4. 边缘贡献比计算过程")
    print("  5. 裁剪率统计")
    print()
    print("⚠️  每100个batch会打印一次详细诊断")
    print("="*80)
    print()
    
    # 模型配置
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
    # 检查文件
    if not Path(model_yaml).exists():
        print(f"❌ 模型配置不存在: {model_yaml}")
        return
    if not Path(data_yaml).exists():
        print(f"❌ 数据配置不存在: {data_yaml}")
        return
    
    print(f"✅ 模型: {model_yaml}")
    print(f"✅ 数据: {data_yaml}")
    print()
    
    # 创建模型
    print("🔄 创建模型...")
    model = YOLO(model_yaml)
    
    # 训练参数（小批量用于调试）
    train_params = {
        'data': data_yaml,
        'epochs': 5,  # 只训练5个epoch用于调试
        'batch': 8,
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
        
        # 输出
        'project': 'runs/detect',
        'name': 'edge_debug',
        'exist_ok': True,
        'pretrained': False,
        'verbose': True,
        'plots': True,
        'save': True,
        'val': True,
        'workers': 8,
    }
    
    print("📊 训练参数（调试模式）：")
    print(f"  - Epochs: {train_params['epochs']} (仅用于调试)")
    print(f"  - Batch: {train_params['batch']}")
    print(f"  - 详细诊断: 每100 batch")
    print()
    
    print("🚀 开始训练（观察诊断输出）...")
    print("="*80)
    print()
    
    try:
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("✅ 训练完成！")
        print("="*80)
        print()
        print("📊 检查诊断输出：")
        print("  1. 是否有异常大/小的值？")
        print("  2. 是否有NaN/Inf？")
        print("  3. 边缘贡献比是否符合预期？")
        print("  4. 哪一步的数值异常？")
        print()
        
    except Exception as e:
        print()
        print("="*80)
        print(f"❌ 训练出错：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
