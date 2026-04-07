#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
🔧 边缘增强训练脚本 - 梯度流修复版

核心修复：
1. ✅ 移除 global_state.py 中的 detach() - 恢复梯度流到GSCNN
2. ✅ 降低 edge_fusion.py 中的融合权重 - 从0.5降到0.2

问题诊断：
- 之前：detach() 切断梯度 → GSCNN无法学习 → 生成随机噪声 → 噪声占比76% → mAP 0.024
- 现在：保留梯度 → GSCNN可以学习 → 边缘特征优化 → 合理权重(20%) → mAP应提升

预期结果：
- 第1个epoch mAP50-95: 0.40+（vs 修复前0.024）
- 边缘贡献比: 12-20%（vs 修复前76%）
- GSCNN开始学习，边缘特征质量逐步提升

注意事项：
- GPU内存使用可能增加10-20%（因为保留梯度）
- 训练初期可能有波动（GSCNN从零开始学习）
- 观察前5个epoch的mAP曲线

成功标志：
- ✅ 第1个epoch mAP50-95 > 0.40
- ✅ 边缘贡献比 < 25%
- ✅ mAP持续上升
"""

import os
import warnings
from pathlib import Path

# 设置环境变量
os.environ['DISABLE_FOURIER_GENERATION'] = '1'  # 禁用傅里叶系数生成

# 抑制警告
warnings.filterwarnings('ignore')

# 导入YOLO
from ultralytics import YOLO

def main():
    """主训练函数"""
    
    print("="*80)
    print("🔧 边缘增强训练 - 梯度流修复版")
    print("="*80)
    print("\n📋 关键修复：")
    print("  1. ✅ 移除 global_state.py 的 detach() → GSCNN可学习")
    print("  2. ✅ 降低 edge_fusion.py 融合权重 0.5→0.2")
    print("\n🎯 预期效果：")
    print("  - 第1个epoch mAP50-95: >0.40（修复前0.024）")
    print("  - 边缘贡献比: 12-20%（修复前76%）")
    print("  - GSCNN开始学习，性能逐步提升")
    print("="*80)
    print()
    
    # 模型配置
    model_yaml = 'ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml'
    
    # 数据配置
    data_yaml = '/root/autodl-tmp/COCO8/coco8.yaml'
    
    # 检查文件是否存在
    if not Path(model_yaml).exists():
        print(f"❌ 错误：模型配置文件不存在: {model_yaml}")
        return
    
    if not Path(data_yaml).exists():
        print(f"❌ 错误：数据配置文件不存在: {data_yaml}")
        return
    
    print(f"✅ 模型配置: {model_yaml}")
    print(f"✅ 数据配置: {data_yaml}")
    print()
    
    # 创建模型
    print("🔄 创建模型...")
    model = YOLO(model_yaml)
    
    # 训练参数（参考 results28/29 的成功配置）
    train_params = {
        # 基础配置
        'data': data_yaml,
        'epochs': 80,
        'batch': 8,
        'imgsz': 640,
        'device': 0,
        
        # 优化器配置
        'optimizer': 'SGD',
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # 数据增强（启用，不禁用）
        'mosaic': 1.0,
        'mixup': 0.1,
        'copy_paste': 0.0,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        
        # 损失函数
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        # 其他
        'project': 'runs/detect',
        'name': 'edge_gradient_fixed',
        'exist_ok': True,
        'pretrained': False,
        'verbose': True,
        'plots': True,
        'save': True,
        'save_period': -1,
        'val': True,
        'amp': True,
        'fraction': 1.0,
        'patience': 50,
        'workers': 8,
        'close_mosaic': 10,
    }
    
    print("📊 训练参数：")
    print(f"  - Epochs: {train_params['epochs']}")
    print(f"  - Batch size: {train_params['batch']}")
    print(f"  - Image size: {train_params['imgsz']}")
    print(f"  - Learning rate: {train_params['lr0']}")
    print(f"  - Optimizer: {train_params['optimizer']}")
    print(f"  - Data augmentation: 启用（Mosaic, MixUp, etc.）")
    print()
    
    print("⚠️  重要提示：")
    print("  1. 观察第1个epoch的mAP50-95，应该>0.40")
    print("  2. 检查边缘贡献比，应该在12-20%")
    print("  3. GPU内存可能增加10-20%（因为保留梯度）")
    print("  4. 前5个epoch可能有波动（GSCNN在学习）")
    print()
    
    # 开始训练
    print("🚀 开始训练...")
    print("="*80)
    print()
    
    try:
        results = model.train(**train_params)
        
        print()
        print("="*80)
        print("✅ 训练完成！")
        print("="*80)
        print("\n📊 关键指标检查：")
        print("  1. 第1个epoch mAP50-95 是否 >0.40？")
        print("  2. 边缘贡献比是否在 12-20%？")
        print("  3. mAP是否持续上升？")
        print("\n如果满足以上条件 → ✅ 修复成功！")
        print("如果不满足 → ❌ 需要进一步调试")
        print("="*80)
        
    except Exception as e:
        print()
        print("="*80)
        print(f"❌ 训练过程中出现错误：{e}")
        print("="*80)
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
