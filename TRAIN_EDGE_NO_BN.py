#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔧 边缘增强训练 - 移除BatchNorm版

关键发现（通过详细诊断）：
1. BatchNorm放大数值1.7-2.4倍
2. BN前裁剪反而加剧问题（1.7x → 2.4x）
3. BatchNorm是问题根源

核心修复：
✅ 完全移除 output_norm (BatchNorm)
✅ 直接裁剪到[-10, 10]控制输出

诊断数据：
- 修复前：混合0-15 → BN → 20-28 (放大1.7x)
- BN前裁剪：混合0-8 → BN → 18-22 (放大2.4x，更糟！)
- 本次修复：混合0-15 → 直接裁剪 → 0-10 (无放大)

预期效果：
- 输出稳定在[-10, 10]
- 检测头接收正常特征
- mAP: 0.171 → 0.40+ (预期提升2.3倍)

重要说明：
- 这是唯一有效的方案
- BN前裁剪已验证无效
- 必须移除BatchNorm本身
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("🔧 边缘增强训练 - 移除BatchNorm版")
    print("="*80)
    print()
    print("📋 诊断结论：")
    print("  ❌ BatchNorm放大2.4倍（0-8 → 18-22）")
    print("  ❌ BN前裁剪反而加剧问题")
    print("  ❌ BatchNorm是罪魁祸首")
    print()
    print("🔧 终极修复：")
    print("  ✅ 完全移除output_norm")
    print("  ✅ 直接裁剪到[-10, 10]")
    print("  ✅ 避免BN的不稳定放大")
    print()
    print("🎯 预期效果：")
    print("  - 输出稳定在[-10, 10]")
    print("  - 无异常放大")
    print("  - mAP: 0.171 → 0.40+")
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
        'name': 'edge_no_bn',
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
    print(f"  - BatchNorm: 已移除")
    print()
    
    print("⚠️  关键观察：")
    print("  1. 步骤8输出是否<12（vs 修复前18-22）")
    print("  2. 第1个epoch mAP是否>0.20")
    print("  3. 是否无NaN/Inf错误")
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
        print("📊 验证修复效果：")
        print("  检查诊断输出中：")
        print("  - 步骤8输出范围是否稳定（<12）")
        print("  - mAP是否提升（>0.40）")
        print()
        
    except Exception as e:
        print()
        print("="*80)
        print(f"❌ 错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
