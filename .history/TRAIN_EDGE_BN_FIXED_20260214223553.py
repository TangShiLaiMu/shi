#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔧 边缘增强训练 - BatchNorm修复版

核心发现：
- 通过详细诊断发现：BatchNorm在放大数值1.7倍！
- 混合后：0-15（正常）→ BatchNorm后：18-28（异常）
- 这是导致mAP低的根本原因

核心修复：
- ✅ 在BatchNorm前裁剪到[-8, 8]
- ✅ 防止BatchNorm放大异常值
- ✅ 预期输出：BatchNorm后应在[-14, 14]范围

预期效果：
- BatchNorm输出：从18-28 → 限制到13-17
- 检测头接收正常特征
- mAP：从0.171 → 0.40+（预期）

诊断数据：
- Results43（修复前）：mAP=0.171，BatchNorm放大1.7倍
- Results44（本次）：预期mAP=0.40+，BatchNorm正常
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("🔧 边缘增强训练 - BatchNorm修复版")
    print("="*80)
    print()
    print("📋 诊断发现：")
    print("  ❌ BatchNorm放大数值1.7倍（12→21, 15→28）")
    print("  ❌ 导致检测头接收异常特征")
    print("  ❌ mAP只有0.171")
    print()
    print("🔧 修复方案：")
    print("  ✅ 在BatchNorm前裁剪到[-8, 8]")
    print("  ✅ 防止BN放大异常值")
    print("  ✅ 预期输出在[-14, 14]范围")
    print()
    print("🎯 预期效果：")
    print("  mAP: 0.171 → 0.40+ (提升2.3倍)")
    print()
    print("="*80)
    print()
    
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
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
        'name': 'edge_bn_fixed',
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
    
    print("📊 训练参数：")
    print(f"  - Epochs: 80")
    print(f"  - Batch: 8")
    print(f"  - 诊断输出: 每100 batch")
    print()
    
    print("⚠️  观察指标：")
    print("  1. BatchNorm后的max是否<18（vs 修复前20-28）")
    print("  2. 第1个epoch mAP是否>0.30（vs 修复前0.01）")
    print("  3. 第10个epoch mAP是否>0.40（vs 修复前0.10）")
    print("  4. 最终mAP是否>0.50（vs 修复前0.17）")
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
        print("📊 成功标志：")
        print("  ✅ BatchNorm后max <18")
        print("  ✅ 第1个epoch mAP >0.30")
        print("  ✅ 最终mAP >0.50")
        print()
        print("如果满足 → 修复成功！")
        print("如果不满足 → 需要进一步调整")
        print()
        
    except Exception as e:
        print()
        print("="*80)
        print(f"❌ 训练错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
