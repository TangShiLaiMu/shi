#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用边缘特征增强的训练脚本
演示如何启用和使用EdgeAwareDetectionLoss
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # 项目根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.nn.modules.network.logic_fixes import apply_logic_fixes


def main():
    parser = argparse.ArgumentParser(description='使用边缘特征增强的YOLO训练')
    parser.add_argument('--model', type=str, default='yolov8n.yaml', 
                       help='模型配置文件或预训练权重')
    parser.add_argument('--data', type=str, default='coco128.yaml', 
                       help='数据集配置文件')
    parser.add_argument('--epochs', type=int, default=100, 
                       help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=16, 
                       help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640, 
                       help='输入图像尺寸')
    parser.add_argument('--device', type=str, default='0', 
                       help='训练设备')
    
    # 边缘特征相关参数
    parser.add_argument('--use-edge-loss', action='store_true', 
                       help='启用边缘感知损失函数')
    parser.add_argument('--edge-weight', type=float, default=0.5, 
                       help='边缘损失权重')
    parser.add_argument('--fourier-weight', type=float, default=0.3, 
                       help='傅里叶损失权重')
    
    # 训练参数
    parser.add_argument('--lr0', type=float, default=0.01, 
                       help='初始学习率')
    parser.add_argument('--warmup-epochs', type=int, default=3, 
                       help='预热轮数')
    parser.add_argument('--save-period', type=int, default=10, 
                       help='模型保存间隔')
    
    args = parser.parse_args()
    
    # 应用逻辑修复
    LOGGER.info("应用边缘特征处理逻辑修复...")
    apply_logic_fixes()
    
    # 创建YOLO模型
    LOGGER.info(f"加载模型: {args.model}")
    model = YOLO(args.model)
    
    # 设置边缘感知损失参数
    if args.use_edge_loss:
        LOGGER.info("启用边缘感知损失函数")
        # 这些参数会在模型的init_criterion方法中使用
        model.model.use_edge_loss = True
        if hasattr(model, 'trainer') and model.trainer:
            model.trainer.args.use_edge_loss = True
            model.trainer.args.edge_weight = args.edge_weight
            model.trainer.args.fourier_weight = args.fourier_weight
    
    # 训练参数
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.imgsz,
        'device': args.device,
        'lr0': args.lr0,
        'warmup_epochs': args.warmup_epochs,
        'save_period': args.save_period,
        'project': 'runs/train_edge',
        'name': 'edge_enhanced',
        'exist_ok': True,
        
        # 边缘特征相关参数
        'use_edge_loss': args.use_edge_loss,
        'edge_weight': args.edge_weight,
        'fourier_weight': args.fourier_weight,
        
        # 优化器设置
        'optimizer': 'SGD',
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # 数据增强
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
    }
    
    # 开始训练
    LOGGER.info("开始训练...")
    LOGGER.info(f"训练参数: {train_args}")
    
    try:
        results = model.train(**train_args)
        LOGGER.info("训练完成!")
        LOGGER.info(f"训练结果: {results}")
        
        # 验证模型
        LOGGER.info("开始验证...")
        val_results = model.val()
        LOGGER.info(f"验证结果: {val_results}")
        
    except Exception as e:
        LOGGER.error(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
