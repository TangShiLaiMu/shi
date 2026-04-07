#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基线测试 - 移除EdgeFusion验证

目的：
1. 测试移除EdgeFusion后的性能
2. 验证EdgeFusion是否是mAP低的根本原因

架构：
- OptimizedGSCNN_edge（层0）：生成边缘特征但不使用
- 标准YOLOv8 backbone（层1-8）
- SPPF（层9）：直接接收层8的纯净输出
- 标准Detect头

预期：
- 如果mAP恢复到0.60+：EdgeFusion是污染源
- 如果mAP仍然0.16：问题在GSCNN或其他地方
"""

import os
import warnings
warnings.filterwarnings('ignore')

os.environ['DISABLE_FOURIER_GENERATION'] = '1'

from ultralytics import YOLO

def main():
    print("="*80)
    print("基线测试 - 移除EdgeFusion")
    print("="*80)
    print()
    print("修改内容:")
    print("  - EdgeFusion从yaml中移除")
    print("  - SPPF直接接收层8的纯净输出")
    print("  - 无特征污染")
    print()
    print("预期结果:")
    print("  - 如果mAP >0.60: EdgeFusion是污染源")
    print("  - 如果mAP ~0.16: 问题在GSCNN")
    print("="*80)
    print()
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml')
        
        train_params = {
            'data': 'datasets/safe.yaml',
            'epochs': 80,
            'batch': 4,  # 降低batch避免OOM
            'imgsz': 640,
            'device': 0,
            'workers': 8,
            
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
            'name': 'baseline_no_edgefusion',
            'exist_ok': True,
            'pretrained': False,
            'verbose': True,
            'save': True,
            'patience': 50,
            'close_mosaic': 10,
        }
        
        print("开始训练...")
        print("="*80)
        print()
        
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("训练完成！")
        print("="*80)
        
        return results
        
    except Exception as e:
        print()
        print("="*80)
        print(f"训练错误: {e}")
        print("="*80)
        import traceback
        traceback.print_exc()
        return None

if __name__ == '__main__':
    main()
