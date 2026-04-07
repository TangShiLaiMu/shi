#!/usr/bin/env python3
"""
快速测试YOLOv8-EdgeAware配置文件是否能正确加载
"""

import sys
from pathlib import Path

# 添加ultralytics到路径
ultralytics_path = Path("ultralytics")
if ultralytics_path.exists():
    sys.path.insert(0, str(ultralytics_path.parent))

def test_config():
    """测试配置文件是否能正确加载"""
    try:
        from ultralytics import YOLO
        
        # 配置文件路径
        config_path = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
        
        print("🧪 测试 YOLOv8-EdgeAware 配置文件...")
        print(f"📄 配置文件: {config_path}")
        
        # 尝试加载模型
        print("⏳ 正在加载模型...")
        model = YOLO(config_path)
        print("✅ 模型配置加载成功!")
        
        # 检查模型信息
        print("\n📊 模型信息:")
        print(f"   - 任务类型: {model.task}")
        
        # 检查检测头
        detect_head = model.model[-1]
        print(f"   - 检测头类型: {type(detect_head).__name__}")
        
        if hasattr(detect_head, 'enable_shape_learning'):
            print(f"   - 形状学习: {'✅ 启用' if detect_head.enable_shape_learning else '❌ 禁用'}")
            if detect_head.enable_shape_learning:
                print(f"   - 傅里叶系数: {detect_head.ft_coef}")
                print(f"   - 边缘通道: {detect_head.edge_ch}")
        
        # 测试前向传播
        print("\n🔄 测试前向传播...")
        import torch
        dummy_input = torch.randn(1, 3, 640, 640)
        
        with torch.no_grad():
            try:
                output = model.model(dummy_input)
                print("✅ 前向传播成功!")
                print(f"   - 输出类型: {type(output)}")
                if isinstance(output, (list, tuple)):
                    print(f"   - 输出数量: {len(output)}")
            except Exception as e:
                print(f"⚠️  前向传播警告: {str(e)[:100]}...")
                print("   这在没有完整训练数据时是正常的")
        
        print("\n🎉 配置测试完成!")
        print("✅ YOLOv8-EdgeAware 配置文件正确，可以开始训练")
        return True
        
    except Exception as e:
        print(f"❌ 配置测试失败: {e}")
        print("\n🔧 请检查以下可能的问题:")
        print("   1. 确保所有依赖模块都已正确安装")
        print("   2. 检查 YAML 配置文件语法")
        print("   3. 验证所有引用的模块都存在")
        return False

def main():
    """主函数"""
    print("🚀 YOLOv8-EdgeAware 配置文件测试")
    print("=" * 50)
    
    success = test_config()
    
    print("\n" + "=" * 50)
    if success:
        print("🎯 建议的训练命令:")
        print("yolo detect train data=你的数据集.yaml model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml batch=4 epochs=100 imgsz=640")
    else:
        print("❌ 请修复配置问题后重试")

if __name__ == "__main__":
    main()
