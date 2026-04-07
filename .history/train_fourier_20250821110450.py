#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 傅里叶检测模型训练脚本
Python版本，替代原来的批处理文件
"""

import os
import sys
import subprocess
import time

def main():
    """主训练函数"""
    
    print("=" * 60)
    print("YOLOv8 傅里叶检测模型训练脚本")
    print("=" * 60)
    print()
    
    print("开始训练傅里叶检测模型...")
    print("模型: ultralytics/cfg/models/v8/yolov8-fourier.yaml")
    print("数据: dataset_config_complete.yaml")
    print("轮数: 100")
    print("批次: 16")
    print("图像尺寸: 640")
    print("设备: 0")
    print("项目: runs")
    print("名称: standard_detection")
    print()
    
    # 构建训练命令
    cmd = [
        sys.executable, "-m", "ultralytics", "yolo", "train",
        "model=ultralytics/cfg/models/v8/yolov8-fourier.yaml",
        "data=dataset_config_complete.yaml",
        "epochs=100",
        "batch=16",
        "imgsz=640",
        "device=0",
        "project=runs",
        "name=standard_detection",
        "pretrained=true",
        "optimizer=auto",
        "lr0=0.01",
        "workers=0",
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
    
    print("执行训练命令...")
    print(" ".join(cmd))
    print("=" * 60)
    
    try:
        # 执行训练命令
        print("开始训练...")
        start_time = time.time()
        
        result = subprocess.run(cmd, check=True, capture_output=False)
        
        end_time = time.time()
        training_time = end_time - start_time
        
        print("=" * 60)
        print("训练成功完成！")
        print(f"训练用时: {training_time:.2f} 秒")
        print("=" * 60)
        print()
        print("模型保存在: runs/standard_detection/weights/")
        print()
        
        return True
        
    except subprocess.CalledProcessError as e:
        print("=" * 60)
        print(f"训练失败！退出代码: {e.returncode}")
        print("=" * 60)
        print()
        print("请检查:")
        print("1. ultralytics 是否正确安装")
        print("2. 模型配置文件是否存在")
        print("3. 数据集配置文件是否正确")
        print("4. GPU是否可用")
        return False
        
    except FileNotFoundError:
        print("=" * 60)
        print("错误: 未找到 ultralytics 模块")
        print("=" * 60)
        print()
        print("请先安装 ultralytics:")
        print("pip install ultralytics")
        return False
        
    except Exception as e:
        print("=" * 60)
        print(f"执行训练时发生未知错误: {e}")
        print("=" * 60)
        return False

def check_environment():
    """检查训练环境"""
    print("检查训练环境...")
    
    # 检查Python版本
    python_version = sys.version_info
    print(f"Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 8):
        print("警告: 建议使用Python 3.8或更高版本")
    
    # 检查ultralytics
    try:
        import ultralytics
        print(f"Ultralytics版本: {ultralytics.__version__}")
    except ImportError:
        print("错误: 未安装ultralytics包")
        print("请运行: pip install ultralytics")
        return False
    
    # 检查配置文件
    model_config = "ultralytics/cfg/models/v8/yolov8-fourier.yaml"
    data_config = "dataset_config_complete.yaml"
    
    if not os.path.exists(model_config):
        print(f"错误: 模型配置文件不存在: {model_config}")
        return False
    
    if not os.path.exists(data_config):
        print(f"错误: 数据集配置文件不存在: {data_config}")
        return False
    
    print("环境检查通过！")
    return True

if __name__ == "__main__":
    print("YOLOv8 傅里叶检测训练脚本启动...")
    print()
    
    # 检查环境
    if not check_environment():
        print("环境检查失败，请解决上述问题后重试")
        input("按回车键退出...")
        sys.exit(1)
    
    print()
    
    # 开始训练
    success = main()
    
    if success:
        print("训练完成！")
    else:
        print("训练失败！")
    
    print()
    input("按回车键退出...")
