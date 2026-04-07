#!/usr/bin/env python3
"""调试测试脚本"""

import sys
import traceback

def debug_test():
    print("🔍 开始调试测试...")
    sys.stdout.flush()
    
    try:
        print("1. 导入ultralytics...")
        sys.stdout.flush()
        from ultralytics import YOLO
        print("✅ 导入成功")
        sys.stdout.flush()
        
        print("2. 加载模型...")
        sys.stdout.flush()
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
        print("✅ 模型加载成功")
        sys.stdout.flush()
        
        print("3. 检查模型属性...")
        sys.stdout.flush()
        print(f"   模型类型: {type(model)}")
        print(f"   模型: {type(model.model)}")
        sys.stdout.flush()
        
        print("4. 测试模型推理...")
        sys.stdout.flush()
        # 创建假数据进行推理测试
        import torch
        test_img = torch.randn(1, 3, 160, 160)
        
        # 直接调用模型
        model.model.eval()
        with torch.no_grad():
            output = model.model(test_img)
        print(f"✅ 推理成功，输出类型: {type(output)}")
        sys.stdout.flush()
        
        print("🎉 所有测试通过！")
        sys.stdout.flush()
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        traceback.print_exc()
        sys.stdout.flush()

if __name__ == "__main__":
    debug_test()

