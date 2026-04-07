#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
边缘增强训练 - 根本修复版（移除Tanh）

核心问题（results44）：
1. 数值问题：边缘特征过大 [0, 23.5]，导致40%信息被裁剪
2. 梯度问题：Tanh对inplace敏感，导致训练崩溃

根本原因分析（用户洞察）：
- 之前的方案：到处禁用inplace（edge_fusion 7处，model.py 3处）
- 问题：治标不治本，代码修改多，维护困难
- 正确方案：在主程序（model3.py）从源头解决

根本修复方案：
1. 用Sigmoid替代Tanh（根据用户洞察）
   - 修复前：BN → Tanh → ReLU（输出0-1，但Tanh极度敏感）
   - 修复后：BN → Sigmoid（输出0-1，稳定不敏感）
   
2. 为什么Sigmoid更好？
   - 输出范围相同：[0, 1]（保持数值控制能力）
   - 对inplace不敏感：反向传播更稳定
   - 避免Tanh的梯度链脆弱性
   
3. 简化保护机制
   - 不需要到处禁用inplace
   - 只需global_state的标准clone
   - 从源头解决问题（治本而非治标）

技术原理：
- BatchNorm：归一化到均值0方差1（输出约±3）
- Sigmoid：平滑压缩到[0, 1]
- 无Tanh脆弱性：梯度计算稳定
- 一处修改：在主程序解决，而非到处修补

预期效果：
- 数值范围：[0, 6] vs 之前[0, 25]（减少76%）
- 梯度计算：正常，无RuntimeError
- 代码维护：简单，只改1处
- mAP提升：0.15 → 0.40+

版本：results45（根本修复版）
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("边缘增强训练 - 归一化修复版")
    print("="*80)
    print()
    print("问题回顾（results44）：")
    print("  1. 原始边缘：[0, 23.5] - ResNet50未归一化")
    print("  2. 混合后：[0, 16.6] - 远超目标")
    print("  3. 硬裁剪：16.6→10 - 损失40%信息")
    print("  4. mAP：0.15 - 远低于预期")
    print()
    print("核心修复：")
    print("  1. model3.py：edge_normalizer（BN+Tanh+ReLU）")
    print("     -> 输出范围：0-25 → 0-6")
    print("  2. edge_fusion.py：裁剪阈值减半")
    print("     -> 输入±12→±6, weighted±6→±3, fused±12→±6, 输出±10→±6")
    print()
    print("预期效果：")
    print("  - 边缘特征：[0, 6] vs [0, 25]")
    print("  - 裁剪损失：<10% vs 40%")
    print("  - mAP：0.40+ vs 0.15")
    print()
    print("="*80)
    print()
    
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
    if not Path(model_yaml).exists() or not Path(data_yaml).exists():
        print("配置文件不存在")
        return
    
    print("配置：")
    print("  - 模型: yolov8n-EdgeOnly.yaml")
    print("  - 数据: COCO8")
    print("  - 归一化: BatchNorm+Tanh+ReLU")
    print()
    
    print("创建模型...")
    model = YOLO(model_yaml)
    
    # 训练参数
    train_params = {
        'data': data_yaml,
        'epochs': 80,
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
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        
        # 损失
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        # 输出
        'project': 'runs/detect',
        'name': 'edge_normalized',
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
    
    print("训练参数：")
    print(f"  - Epochs: 80")
    print(f"  - Batch: 8")
    print(f"  - 边缘归一化: 已启用")
    print()
    
    print("关键观察点：")
    print("  1. 步骤1边缘特征：应该<6（vs 之前23）")
    print("  2. 步骤7混合后：应该<8（vs 之前16.6）")
    print("  3. 步骤8裁剪率：应该<10%（vs 之前40%）")
    print("  4. 第1 epoch mAP：应该>0.05（vs 0.00661）")
    print("  5. 最终mAP：应该>0.40（vs 0.15）")
    print()
    
    print("开始训练...")
    print("="*80)
    print()
    
    try:
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("训练完成")
        print("="*80)
        print()
        print("验证修复效果：")
        print("  1. 检查步骤1边缘特征范围（应该<6）")
        print("  2. 检查步骤8裁剪率（应该<10%）")
        print("  3. 检查mAP提升（应该>0.40）")
        print()
        
    except Exception as e:
        print()
        print("="*80)
        print(f"错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
