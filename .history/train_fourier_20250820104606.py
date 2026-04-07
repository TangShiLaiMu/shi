#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 傅里叶检测模型训练脚本
"""

import argparse
from ultralytics.models.yolo.detect.fourier_trainer import create_fourier_trainer


def train_fourier_model(args):
    """训练傅里叶检测模型"""
    
    # 1. 创建傅里叶训练器
    if args.model_path:
        # 从现有模型加载
        trainer = create_fourier_trainer(
            cfg=args.model_path,
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            exist_ok=True,
            pretrained=args.pretrained,
            optimizer=args.optimizer,
            lr0=args.lr0,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            warmup_momentum=args.warmup_momentum,
            warmup_bias_lr=args.warmup_bias_lr,
            box=args.box,
            cls=args.cls,
            dfl=args.dfl,
            fourier=args.fourier,  # 傅里叶损失权重
            pose=args.pose,
            kobj=args.kobj,
            label_smoothing=args.label_smoothing,
            nbs=args.nbs,
            overlap_mask=args.overlap_mask,
            mask_ratio=args.mask_ratio,
            dropout=args.dropout,
            val=args.val,
            plots=args.plots,
        )
        print(f"从 {args.model_path} 加载模型")
    else:
        # 创建新的傅里叶模型
        trainer = create_fourier_trainer(
            cfg='ultralytics/cfg/models/v8/yolov8-fourier.yaml',
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            exist_ok=True,
            pretrained=args.pretrained,
            optimizer=args.optimizer,
            lr0=args.lr0,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            warmup_momentum=args.warmup_momentum,
            warmup_bias_lr=args.warmup_bias_lr,
            box=args.box,
            cls=args.cls,
            dfl=args.dfl,
            fourier=args.fourier,  # 傅里叶损失权重
            pose=args.pose,
            kobj=args.kobj,
            label_smoothing=args.label_smoothing,
            nbs=args.nbs,
            overlap_mask=args.overlap_mask,
            mask_ratio=args.mask_ratio,
            dropout=args.dropout,
            val=args.val,
            plots=args.plots,
        )
        print("创建新的傅里叶检测模型")
    
    # 2. 开始训练
    print("开始训练傅里叶检测模型...")
    results = trainer.train_fourier_detection()
    
    # 3. 验证模型
    if args.val:
        print("验证模型性能...")
        val_results = trainer.validate_fourier_model()
        print(f"验证结果: {val_results}")
    
    # 4. 保存模型
    if args.save:
        model_path = f"{args.project}/{args.name}/weights/best.pt"
        print(f"模型已保存到: {model_path}")
    
    return trainer, results


def main():
    parser = argparse.ArgumentParser(description='训练YOLOv8傅里叶检测模型')
    
    # 模型参数
    parser.add_argument('--model-path', type=str, default='', help='预训练模型路径')
    parser.add_argument('--data', type=str, default='coco.yaml', help='数据集配置文件')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--imgsz', type=int, default=640, help='图像尺寸')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--device', type=str, default='', help='设备 (cpu, 0, 1, ...)')
    parser.add_argument('--workers', type=int, default=8, help='数据加载器工作进程数')
    
    # 优化器参数
    parser.add_argument('--optimizer', type=str, default='auto', help='优化器 (SGD, Adam, etc.)')
    parser.add_argument('--lr0', type=float, default=0.01, help='初始学习率')
    parser.add_argument('--weight-decay', type=float, default=0.0005, help='权重衰减')
    parser.add_argument('--warmup-epochs', type=float, default=3.0, help='预热轮数')
    parser.add_argument('--warmup-momentum', type=float, default=0.8, help='预热动量')
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1, help='预热偏置学习率')
    
    # 损失函数参数
    parser.add_argument('--box', type=float, default=7.5, help='边界框损失权重')
    parser.add_argument('--cls', type=float, default=0.5, help='分类损失权重')
    parser.add_argument('--dfl', type=float, default=1.5, help='DFL损失权重')
    parser.add_argument('--fourier', type=float, default=1.0, help='傅里叶损失权重')
    parser.add_argument('--pose', type=float, default=12.0, help='姿态损失权重')
    parser.add_argument('--kobj', type=float, default=2.0, help='关键点目标损失权重')
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='标签平滑')
    
    # 其他参数
    parser.add_argument('--nbs', type=int, default=64, help='标称批次大小')
    parser.add_argument('--overlap-mask', action='store_true', help='掩膜重叠')
    parser.add_argument('--mask-ratio', type=int, default=4, help='掩膜下采样比率')
    parser.add_argument('--dropout', type=float, default=0.0, help='使用分类器dropout')
    parser.add_argument('--val', action='store_true', help='训练后验证')
    parser.add_argument('--plots', action='store_true', help='保存训练图表')
    parser.add_argument('--pretrained', action='store_true', help='使用预训练权重')
    parser.add_argument('--save', action='store_true', help='保存模型')
    
    # 输出参数
    parser.add_argument('--project', type=str, default='runs/detect', help='项目名称')
    parser.add_argument('--name', type=str, default='fourier_detection', help='实验名称')
    
    args = parser.parse_args()
    
    # 训练模型
    trainer, results = train_fourier_model(args)
    
    print("训练完成！")
    return trainer, results


if __name__ == "__main__":
    main()
