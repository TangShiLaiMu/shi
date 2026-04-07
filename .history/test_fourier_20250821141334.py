#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的傅里叶检测测试脚本
"""

from ultralytics import YOLO
import os

def main():
    """主测试函数"""
    
    print("=" * 50)
    print("傅里叶检测测试脚本")
    print("=" * 50)
    
    try:
        # 加载模型
        print("加载模型...")
        try:
            # 尝试加载傅里叶模型
            model = YOLO("ultralytics/cfg/models/v8/yolov8-fourier.yaml")
            print("傅里叶模型加载成功！")
        except Exception as e:
            print(f"傅里叶模型加载失败: {e}")
            print("使用预训练模型...")
            model = YOLO("yolov8n.pt")
            print("预训练模型加载成功！")
        
        # 开始训练
        print("开始训练...")
        results = model.train(
            data="dataset_config_complete.yaml",
            epochs=3,  # 只训练3轮用于测试
            imgsz=640,
            batch=4,
            device=0,
            project="runs",
            name="test_fourier"
        )
        
        print("训练完成！")
        return True
        
    except Exception as e:
        print(f"训练失败: {e}")
        return False

if __name__ == "__main__":
    main()
