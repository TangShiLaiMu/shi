#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
边缘增强训练 - 异常检测版

启用torch.autograd.set_detect_anomaly(True)
精确定位导致梯度错误的操作
"""

import os
import warnings
from pathlib import Path
import torch

# 🔍 关键：启用异常检测！
torch.autograd.set_detect_anomaly(True)
print("="*80)
print("🔍 异常检测已启用！")
print("="*80)
print("如果遇到梯度错误，将显示详细的操作栈")
print("这会帮助我们精确定位问题所在")
print("="*80)
print()

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("边缘增强训练 - 异常检测版")
    print()
    print("配置:")
    print("  - 异常检测: 已启用")
    print("  - Epochs: 5 (快速测试)")
    print("  - 目标: 定位梯度问题")
    print()
    
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
    if not Path(model_yaml).exists() or not Path(data_yaml).exists():
        print("配置文件不存在")
        return
    
    print("创建模型...")
    model = YOLO(model_yaml)
    
    # 快速测试参数
    train_params = {
        'data': data_yaml,
        'epochs': 5,  # 只训练5个epoch，快速测试
        'batch': 8,
        'imgsz': 640,
        'device': 0,
        
        'optimizer': 'SGD',
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        'mosaic': 1.0,
        'mixup': 0.1,
        'translate': 0.1,
        'scale': 0.5,
        'fliplr': 0.5,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        'project': 'runs/detect',
        'name': 'edge_anomaly_detect',
        'exist_ok': True,
        'pretrained': False,
        'verbose': True,
        'plots': True,
        'save': True,
        'val': True,
        'amp': True,
        'patience': 50,
        'workers': 8,
        'close_mosaic': 10,
    }
    
    print("开始训练（异常检测模式）...")
    print("="*80)
    print()
    
    try:
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("训练完成！没有发现梯度错误！")
        print("="*80)
        
    except RuntimeError as e:
        print()
        print("="*80)
        print("捕获到梯度错误！")
        print("="*80)
        print()
        print("错误信息：")
        print(str(e))
        print()
        print("="*80)
        print("详细堆栈（异常检测提供）：")
        print("="*80)
        import traceback
        traceback.print_exc()
        print()
        print("="*80)
        print("请查看上面的堆栈信息，找出具体哪个操作导致了inplace修改")
        print("="*80)
        
    except Exception as e:
        print()
        print("="*80)
        print(f"其他错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
