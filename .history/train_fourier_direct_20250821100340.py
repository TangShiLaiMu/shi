#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接使用ultralytics命令行进行傅里叶检测训练
"""

import os
import subprocess
import sys

def run_training():
    """运行傅里叶检测训练"""
    
    # 训练参数
    model = "ultralytics/cfg/models/v8/yolov8.yaml"
    data = "dataset_config.yaml"
    epochs = 100
    batch = 16
    imgsz = 640
    device = 0
    project = "runs"
    name = "standard_detection"
    
    print("=" * 60)
    print("开始YOLOv8傅里叶检测模型训练")
    print("=" * 60)
    print(f"模型: {model}")
    print(f"数据: {data}")
    print(f"轮数: {epochs}")
    print(f"批次: {batch}")
    print(f"图像尺寸: {imgsz}")
    print(f"设备: {device}")
    print(f"项目: {project}")
    print(f"名称: {name}")
    print("=" * 60)
    
    # 构建训练命令
    cmd = [
        sys.executable, "-m", "ultralytics",
        "train",
        f"model={model}",
        f"data={data}",
        f"epochs={epochs}",
        f"batch={batch}",
        f"imgsz={imgsz}",
        f"device={device}",
        f"project={project}",
        f"name={name}",
        "pretrained=true",
        "optimizer=auto",
        "lr0=0.01",
        "weight_decay=0.0005",
        "warmup_epochs=3.0",
        "warmup_momentum=0.8",
        "warmup_bias_lr=0.1",
        "box=7.5",
        "cls=0.5",
        "dfl=1.5",
        "pose=12.0",
        "kobj=2.0",
        "label_smoothing=0.0",
        "nbs=64",
        "overlap_mask=false",
        "mask_ratio=4",
        "dropout=0.0",
        "val=true",
        "plots=true",
        "exist_ok=true"
    ]
    
    print("执行训练命令:")
    print(" ".join(cmd))
    print("=" * 60)
    
    try:
        # 执行训练命令
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        
        print("训练成功完成！")
        print("=" * 60)
        print("训练输出:")
        print(result.stdout)
        
        if result.stderr:
            print("错误输出:")
            print(result.stderr)
            
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"训练失败，错误代码: {e.returncode}")
        print("错误输出:")
        print(e.stderr)
        return False
        
    except Exception as e:
        print(f"执行训练时发生错误: {e}")
        return False

def run_fourier_training():
    """运行傅里叶检测训练（使用自定义训练器）"""
    
    print("尝试使用傅里叶训练器...")
    
    try:
        # 导入傅里叶训练器
        from ultralytics.models.yolo.detect.fourier_trainer import create_fourier_trainer
        
        # 创建傅里叶训练器
        trainer = create_fourier_trainer(
            cfg="ultralytics/cfg/models/v8/yolov8-fourier.yaml",
            data="dataset_config.yaml",
            epochs=100,
            imgsz=640,
            batch=16,
            device=0,
            project="runs",
            name="standard_detection",
            exist_ok=True,
            pretrained=True,
            ft_coef=10,  # 傅里叶系数项数
            lambda_ft=1.0,  # 傅里叶损失权重
        )
        
        print("傅里叶训练器创建成功，开始训练...")
        
        # 开始训练
        results = trainer.train_fourier_detection()
        
        print("傅里叶检测训练完成！")
        return True
        
    except Exception as e:
        print(f"傅里叶训练器失败: {e}")
        print("回退到标准训练...")
        return run_training()

if __name__ == "__main__":
    print("选择训练方式:")
    print("1. 标准YOLO训练")
    print("2. 傅里叶检测训练")
    
    try:
        choice = input("请输入选择 (1 或 2，默认1): ").strip()
        if choice == "2":
            success = run_fourier_training()
        else:
            success = run_training()
            
        if success:
            print("训练完成！")
        else:
            print("训练失败！")
            
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
