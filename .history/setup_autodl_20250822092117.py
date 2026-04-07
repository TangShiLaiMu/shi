#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoDL环境配置脚本
用于检查和安装YOLOv8傅里叶检测所需的依赖
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """运行命令并显示结果"""
    print(f"\n{'='*50}")
    print(f"正在{description}...")
    print(f"命令: {command}")
    print('='*50)
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ 成功!")
            if result.stdout:
                print("输出:", result.stdout)
        else:
            print("❌ 失败!")
            if result.stderr:
                print("错误:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"❌ 执行失败: {e}")
        return False

def check_python_version():
    """检查Python版本"""
    version = sys.version_info
    print(f"Python版本: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Python版本符合要求 (>=3.8)")
        return True
    else:
        print("❌ Python版本不符合要求，需要Python 3.8+")
        return False

def check_pytorch():
    """检查PyTorch安装"""
    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"GPU数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        return True
    except ImportError:
        print("❌ PyTorch未安装")
        return False

def check_ultralytics():
    """检查Ultralytics安装"""
    try:
        import ultralytics
        print(f"Ultralytics版本: {ultralytics.__version__}")
        return True
    except ImportError:
        print("❌ Ultralytics未安装")
        return False

def install_dependencies():
    """安装必要的依赖"""
    print("\n" + "="*60)
    print("开始安装依赖...")
    print("="*60)
    
    # 安装ultralytics（开发模式）
    success = run_command("pip install -e .", "安装Ultralytics（开发模式）")
    
    # 安装其他可能需要的依赖
    additional_deps = [
        "opencv-python>=4.6.0",
        "pillow>=7.1.2", 
        "matplotlib>=3.3.0",
        "seaborn>=0.11.0",
        "pandas>=1.1.4",
        "scipy>=1.4.1",
        "tqdm>=4.64.0"
    ]
    
    for dep in additional_deps:
        run_command(f"pip install {dep}", f"安装 {dep}")

def check_dataset():
    """检查数据集配置"""
    print("\n" + "="*60)
    print("检查数据集配置...")
    print("="*60)
    
    dataset_path = Path("datasets")
    if dataset_path.exists():
        print(f"✅ 数据集目录存在: {dataset_path.absolute()}")
        
        # 检查训练和验证文件
        train_txt = dataset_path / "train.txt"
        val_txt = dataset_path / "val.txt"
        
        if train_txt.exists():
            print(f"✅ 训练文件存在: {train_txt}")
        else:
            print(f"❌ 训练文件不存在: {train_txt}")
            
        if val_txt.exists():
            print(f"✅ 验证文件存在: {val_txt}")
        else:
            print(f"❌ 验证文件不存在: {val_txt}")
    else:
        print(f"❌ 数据集目录不存在: {dataset_path.absolute()}")

def check_model_config():
    """检查模型配置"""
    print("\n" + "="*60)
    print("检查模型配置...")
    print("="*60)
    
    model_config = Path("ultralytics/cfg/models/v8/yolov8-fourier.yaml")
    if model_config.exists():
        print(f"✅ 傅里叶模型配置存在: {model_config}")
    else:
        print(f"❌ 傅里叶模型配置不存在: {model_config}")

def main():
    """主函数"""
    print("🚀 AutoDL环境配置脚本")
    print("="*60)
    
    # 检查Python版本
    if not check_python_version():
        return False
    
    # 检查PyTorch
    if not check_pytorch():
        print("请先安装PyTorch: pip install torch torchvision")
        return False
    
    # 检查Ultralytics
    if not check_ultralytics():
        print("正在安装Ultralytics...")
        install_dependencies()
    
    # 检查数据集
    check_dataset()
    
    # 检查模型配置
    check_model_config()
    
    print("\n" + "="*60)
    print("✅ 环境检查完成！")
    print("="*60)
    
    print("\n📋 下一步操作:")
    print("1. 确保数据集已正确配置")
    print("2. 运行测试: python test_fourier.py")
    print("3. 开始训练: python power_test.py")
    
    return True

if __name__ == "__main__":
    main()
