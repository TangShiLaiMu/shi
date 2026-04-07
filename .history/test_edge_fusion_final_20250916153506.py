#!/usr/bin/env python3
"""测试EdgeFusion尺寸匹配修复"""

import sys
import os
sys.path.append('.')

try:
    # 导入必要的模块
    from ultralytics import YOLO
    import torch
    
    print("✅ 开始测试EdgeFusion尺寸匹配修复...")
    
    # 设置调试模式
    os.environ['DEBUG_EDGE_FUSION'] = 'True'
    
    # 创建模型
    model_config = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
    print(f"📁 加载模型配置: {model_config}")
    
    # 初始化模型
    model = YOLO(model_config)
    print("✅ 模型初始化成功")
    
    # 创建测试输入
    test_input = torch.randn(1, 3, 640, 640)
    print(f"📊 测试输入形状: {test_input.shape}")
    
    # 设置为评估模式进行前向传播测试
    model.model.eval()
    
    with torch.no_grad():
        print("🔄 执行前向传播...")
        output = model.model(test_input)
        print(f"✅ 前向传播成功! 输出类型: {type(output)}")
        
        if isinstance(output, tuple):
            print(f"📊 双检测头输出:")
            for i, out in enumerate(output):
                print(f"   检测头 {i}: {type(out)} - {out.shape if hasattr(out, 'shape') else 'N/A'}")
        else:
            print(f"📊 单检测头输出: {output.shape if hasattr(output, 'shape') else 'N/A'}")
    
    print("🎉 EdgeFusion尺寸匹配修复测试完成!")
    
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
