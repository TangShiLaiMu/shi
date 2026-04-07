#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的YOLOv8傅里叶检测模型训练脚本
使用用户提供的参数进行训练
"""

import os
import sys
from ultralytics import YOLO
from ultralytics.models.yolo.detect.fourier_trainer import create_fourier_trainer

def main():
    """主训练函数"""
    
    # 训练参数（来自用户输入）
    model_path = "ultralytics/cfg/models/v8/yolov8-fourier.yaml"
    data_path = "dataset_config.yaml"
    epochs = 100
    batch_size = 16
    imgsz = 640
    device = 0
    project = "runs"
    name = "standard_detection"
    
    print("=" * 60)
    print("开始YOLOv8傅里叶检测模型训练")
    print("=" * 60)
    print(f"模型配置: {model_path}")
    print(f"数据集配置: {data_path}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"图像尺寸: {imgsz}")
    print(f"设备: {device}")
    print(f"项目名称: {project}")
    print(f"实验名称: {name}")
    print("=" * 60)
    
    try:
        # 方法1: 使用傅里叶训练器（推荐）
        print("使用傅里叶训练器进行训练...")
        
        # 创建傅里叶训练器
        trainer = create_fourier_trainer(
            cfg=model_path,
            data=data_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            project=project,
            name=name,
            exist_ok=True,
            pretrained=True,
            optimizer='auto',
            lr0=0.01,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            fourier=1.0,  # 傅里叶损失权重
            pose=12.0,
            kobj=2.0,
            label_smoothing=0.0,
            nbs=64,
            overlap_mask=False,
            mask_ratio=4,
            dropout=0.0,
            val=True,
            plots=True,
            ft_coef=10,  # 傅里叶系数项数
            ft_lr_multiplier=1.0,  # 傅里叶参数学习率倍数
            lambda_ft=1.0,  # 傅里叶损失权重
            lambda_cls=1.0,  # 分类损失权重
            lambda_iou=1.0,  # IoU损失权重
            lambda_shape=0.5,  # 形状损失权重
        )
        
        # 开始训练
        print("开始训练傅里叶检测模型...")
        results = trainer.train_fourier_detection()
        
        # 验证模型
        print("验证模型性能...")
        val_results = trainer.validate_fourier_model()
        print(f"验证结果: {val_results}")
        
        print("=" * 60)
        print("傅里叶检测模型训练完成！")
        print(f"模型保存在: {project}/{name}/weights/")
        print("=" * 60)
        
        return trainer, results
        
    except Exception as e:
        print(f"傅里叶训练器训练失败: {e}")
        print("尝试使用标准YOLO训练器...")
        
        try:
            # 方法2: 使用标准YOLO训练器作为备选
            print("使用标准YOLO训练器进行训练...")
            
            # 加载模型
            model = YOLO(model_path)
            
            # 开始训练
            results = model.train(
                data=data_path,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                device=device,
                project=project,
                name=name,
                exist_ok=True,
                pretrained=True,
                optimizer='auto',
                lr0=0.01,
                weight_decay=0.0005,
                warmup_epochs=3.0,
                warmup_momentum=0.8,
                warmup_bias_lr=0.1,
                box=7.5,
                cls=0.5,
                dfl=1.5,
                pose=12.0,
                kobj=2.0,
                label_smoothing=0.0,
                nbs=64,
                overlap_mask=False,
                mask_ratio=4,
                dropout=0.0,
                val=True,
                plots=True,
            )
            
            print("=" * 60)
            print("标准YOLO模型训练完成！")
            print(f"模型保存在: {project}/{name}/weights/")
            print("=" * 60)
            
            return model, results
            
        except Exception as e2:
            print(f"标准YOLO训练也失败: {e2}")
            print("请检查配置文件和依赖项")
            return None, None

if __name__ == "__main__":
    main()
