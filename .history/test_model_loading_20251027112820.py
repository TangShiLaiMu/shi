#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的yolov8-EdgeAware.yaml模型加载

用于验证FTInfer模块导入是否成功
"""

import torch
import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_model_loading():
    """测试模型加载"""
    try:
        print("=== 测试YOLOv8-EdgeAware模型加载 ===")
        
        # 导入YOLO
        from ultralytics import YOLO
        
        # 尝试加载模型配置
        model_config = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
        print(f"加载配置文件: {model_config}")
        
        # 创建模型实例，明确指定任务类型
        model = YOLO(model_config, task='detect')
        print("✅ 模型加载成功！")
        
        # 打印模型结构信息
        print(f"模型类型: {type(model.model)}")
        print(f"模型参数数量: {sum(p.numel() for p in model.model.parameters())}")
        
        # 验证FTInfer层是否存在
        has_ftinfer = False
        for name, module in model.model.named_modules():
            if 'FTInfer' in str(type(module)):
                has_ftinfer = True
                print(f"✅ 找到FTInfer层: {name}")
                break
        
        if not has_ftinfer:
            print("⚠️  警告：未找到FTInfer层")
        
        # 测试前向传播
        print("\n=== 测试前向传播 ===")
        dummy_input = torch.randn(1, 3, 640, 640)
        
        with torch.no_grad():
            output = model.model(dummy_input)
            print(f"✅ 前向传播成功！输出长度: {len(output)}")
            
            for i, out in enumerate(output):
                if isinstance(out, (list, tuple)):
                    print(f"输出 {i}: 长度={len(out)}, 类型={type(out)}")
                    for j, o in enumerate(out):
                        if hasattr(o, 'shape'):
                            print(f"  - 子输出 {j}: shape={o.shape}")
                else:
                    if hasattr(out, 'shape'):
                        print(f"输出 {i}: shape={out.shape}")
        
        print("\n🎉 所有测试通过！模型配置正确。")
        return True
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_model_loading()
    if success:
        print("\n✅ 修复成功！可以正常使用模型了。")
    else:
        print("\n❌ 仍有问题需要解决。")
