#!/usr/bin/env python3
"""简单的训练测试"""

import torch
from ultralytics import YOLO

def main():
    print("🚀 开始简单训练测试...")
    
    # 加载模型
    print("📦 加载EdgeAware模型...")
    model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
    print("✅ 模型加载成功")
    
    # 创建一个非常小的训练任务
    print("🎯 开始训练...")
    try:
        results = model.train(
            data="datasets/safe.yaml",
            epochs=1,
            batch=1,      # 非常小的批次 
            imgsz=160,    # 非常小的图像尺寸
            workers=0,
            device='cpu',
            save=False,   # 不保存模型
            plots=False,  # 不生成图表
            verbose=False # 减少输出
        )
        print("🎉 训练测试成功完成！")
        print(f"结果: {type(results)}")
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

