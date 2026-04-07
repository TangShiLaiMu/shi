#!/usr/bin/env python3
"""测试EdgeFusion尺寸修复"""

import torch
from ultralytics import YOLO

def test_edge_fusion_fix():
    print("🔧 测试EdgeFusion尺寸修复")
    print("=" * 40)
    
    try:
        # 加载模型
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
        print("✅ 模型加载成功")
        
        # 测试验证模式
        model.model.eval()
        print("🔍 测试验证模式前向传播...")
        
        test_input = torch.randn(1, 3, 320, 320)
        
        with torch.no_grad():
            output = model.model(test_input)
        
        print("✅ 验证模式前向传播成功")
        print(f"   输出类型: {type(output)}")
        
        print("🎉 EdgeFusion尺寸问题修复成功！")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_edge_fusion_fix()
    print(f"\n结果: {'成功' if success else '失败'}")
