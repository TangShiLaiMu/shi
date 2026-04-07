#!/usr/bin/env python3
"""
简单的模型加载测试
"""

def test_simple_config():
    try:
        print("测试简化配置...")
        from ultralytics import YOLO
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-simple.yaml')
        print("✅ 简化配置加载成功")
        return True
    except Exception as e:
        print(f"❌ 简化配置失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_full_config():
    try:
        print("测试完整配置...")
        from ultralytics import YOLO
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ 完整配置加载成功")
        return True
    except Exception as e:
        print(f"❌ 完整配置失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🧪 开始模型配置测试")
    
    simple_ok = test_simple_config()
    print()
    
    if simple_ok:
        full_ok = test_full_config()
        if full_ok:
            print("\n🎉 所有配置都正常！")
        else:
            print("\n⚠️  简化版本正常，但完整版本有问题")
    else:
        print("\n❌ 基本配置都有问题，需要检查环境")
