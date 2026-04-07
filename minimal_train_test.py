#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
极简训练测试脚本 - 只保留核心训练和错误检查功能
"""

import os
import torch
from ultralytics import YOLO

def main():
    """极简训练函数"""
    print("🚀 极简边缘增强训练测试")
    print("=" * 40)
    
    # 环境检查
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    
    # 创建模型
    model_path = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
    
    try:
        if os.path.exists(model_path):
            print(f"✅ 使用边缘增强配置")
            model = YOLO(model_path)
        else:
            print(f"⚠️  使用标准模型")
            model = YOLO('yolov8n.pt')
            
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        return False
    
    # 数据集检查
    data_path = "datasets/safe.yaml"
    if not os.path.exists(data_path):
        data_path = "coco128.yaml"
        print(f"使用默认数据集: {data_path}")
    
    # 训练配置
    config = {
        'data': data_path,
        'epochs': 2,
        'batch': 2,
        'device': '0',
        'imgsz': 320,  # 小尺寸加速训练
        'workers': 1,
        'project': 'runs/minimal_test',
        'name': 'edge_test',
        'exist_ok': True,
        'verbose': True,
        'save': False,  # 不保存模型
        'plots': False, # 不生成图表
        'val': False,   # 跳过验证
    }
    
    print("训练配置:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # 开始训练
    print("\n开始训练...")
    try:
        results = model.train(**config)
        print("✅ 训练完成")
        return True
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        
        # 错误分析
        error_str = str(e)
        if "NoneType" in error_str and "iterable" in error_str:
            print("🔍 错误分析: 配置参数传递问题")
            print("💡 建议: 检查模型配置文件和参数格式")
        elif "CUDA" in error_str:
            print("🔍 错误分析: CUDA相关问题")
            print("💡 建议: 尝试使用CPU训练")
        elif "memory" in error_str.lower():
            print("🔍 错误分析: 内存不足")
            print("💡 建议: 减少批次大小或图像尺寸")
        else:
            print("🔍 错误分析: 其他错误")
            print("💡 建议: 检查数据集路径和格式")
        
        return False

if __name__ == "__main__":
    success = main()
    
    print("\n" + "=" * 40)
    if success:
        print("🎉 测试成功")
    else:
        print("❌ 测试失败")
    print("=" * 40)























