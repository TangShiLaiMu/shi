#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoDL环境检查脚本
"""

import torch
import sys
import subprocess

def check_environment():
    """检查环境配置"""
    print("="*60)
    print("AutoDL环境检查")
    print("="*60)
    
    # 检查Python版本
    print(f"Python版本: {sys.version}")
    
    # 检查PyTorch
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"GPU {i} 内存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    
    # 检查ultralytics
    try:
        import ultralytics
        print(f"Ultralytics版本: {ultralytics.__version__}")
    except ImportError:
        print("❌ Ultralytics未安装")
    
    # 检查其他依赖
    deps = ['cv2', 'PIL', 'matplotlib', 'numpy', 'pandas']
    for dep in deps:
        try:
            __import__(dep)
            print(f"✅ {dep} 已安装")
        except ImportError:
            print(f"❌ {dep} 未安装")

if __name__ == "__main__":
    check_environment()
