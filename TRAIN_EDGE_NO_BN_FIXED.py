#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔧 边缘增强训练 - 完全移除BatchNorm版（梯度错误修复）

问题诊断：
1. ✅ 数值问题已解决（输出0-10，vs之前18-22）
2. ❌ 梯度裁剪报错：output_norm参数仍存在但无梯度

根本原因：
- 虽然注释掉了output_norm的forward调用
- 但self.output_norm对象仍在__init__中创建
- 其参数（weight, bias）仍在模型中
- 这些参数没有梯度（因为没被使用）
- 梯度裁剪遇到None梯度 → 报错

终极修复：
✅ 在__init__中也注释掉self.output_norm的创建
✅ 这样参数不会加入模型
✅ 梯度裁剪不会遇到None梯度

验证效果：
- 输出：稳定在0-10（已验证）
- 训练：应该能正常完成（本次修复目标）
- mAP：预期0.40+
"""

import os
import warnings
from pathlib import Path

os.environ['DISABLE_FOURIER_GENERATION'] = '1'
warnings.filterwarnings('ignore')

from ultralytics import YOLO

def main():
    print("="*80)
    print("边缘增强训练 - 完全移除BatchNorm版（梯度错误修复）")
    print("="*80)
    print()
    print("问题回顾：")
    print("  1. BatchNorm放大2.4倍（0-8 → 18-22）")
    print("     -> 修复：注释forward中的output_norm调用")
    print("     -> 结果：输出正常（0-10）")
    print()
    print("  2. 梯度裁剪报错")
    print("     -> 原因：output_norm参数仍存在但无梯度")
    print("     -> 修复：在__init__中也注释掉创建")
    print()
    print("修复验证：")
    print("  - 数值范围：已正常（0-10）")
    print("  - 梯度裁剪：应该不再报错")
    print("  - 训练完成：预期80 epochs")
    print("  - mAP提升：0.171 → 0.40+")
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
    print("  - BatchNorm: 完全移除（__init__中也删除）")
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
        'name': 'edge_no_bn_fixed',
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
    print(f"  - output_norm: 完全移除（__init__+forward）")
    print()
    
    print("成功标志：")
    print("  1. 无梯度裁剪错误")
    print("  2. 步骤8输出<12")
    print("  3. 第1 epoch mAP>0.20")
    print("  4. 最终mAP>0.40")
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
        print("  1. 检查是否完成80 epochs（vs 之前crash）")
        print("  2. 步骤8输出是否稳定<12")
        print("  3. mAP是否>0.40")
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
