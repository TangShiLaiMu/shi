#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试诊断代码 - 只训练1个epoch看看print输出
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("🔍 快速诊断测试 - 1个epoch")
    print("="*80)
    print()
    print("目的：快速查看诊断print输出，定位数值问题")
    print("每100个batch会打印详细的数值追踪")
    print()
    print("="*80)
    print()
    
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
    if not Path(model_yaml).exists() or not Path(data_yaml).exists():
        print("❌ 配置文件不存在")
        return
    
    print("创建模型...")
    model = YOLO(model_yaml)
    
    train_params = {
        'data': data_yaml,
        'epochs': 1,  # 只训练1个epoch
        'batch': 8,
        'imgsz': 640,
        'device': 0,
        'optimizer': 'SGD',
        'lr0': 0.01,
        'project': 'runs/detect',
        'name': 'edge_diagnostic_test',
        'exist_ok': True,
        'verbose': True,
    }
    
    print("开始训练（观察每100个batch的诊断输出）...")
    print("="*80)
    print()
    
    try:
        model.train(**train_params)
        print()
        print("="*80)
        print("✅ 测试完成！检查上面的诊断输出")
        print("="*80)
        print()
        print("重点关注：")
        print("  1. 边缘贡献比(实际) 是否过高（>50%）")
        print("  2. 是否有超大值警告")
        print("  3. 裁剪率是否过高（>10%）")
        print("  4. 哪一步出现数值跳变")
        print()
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
