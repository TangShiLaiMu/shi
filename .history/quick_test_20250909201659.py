#!/usr/bin/env python3
"""
快速测试YOLOv8-EdgeAware模型
"""

def main():
    try:
        print("🧪 开始测试YOLOv8-EdgeAware模型...")
        from ultralytics import YOLO
        
        # 加载模型
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ 模型配置加载成功!")
        
        # 检查模型信息
        print(f"   任务类型: {model.task}")
        print(f"   模型类型: {type(model.model).__name__}")
        
        # 正确访问检测头
        detection_model = model.model
        if hasattr(detection_model, 'model') and detection_model.model:
            detect_head = detection_model.model[-1]
            print(f"   检测头类型: {type(detect_head).__name__}")
            
            # 检查是否是我们的自定义检测头
            if hasattr(detect_head, 'nc'):
                print(f"   类别数: {detect_head.nc}")
            
            if hasattr(detect_head, 'ft_coef'):
                print(f"   傅里叶系数项数: {detect_head.ft_coef}")
                
            if hasattr(detect_head, 'enable_shape_learning'):
                print(f"   形状学习: {'启用' if detect_head.enable_shape_learning else '禁用'}")
        
        # 测试前向传播
        print("\n🔄 测试前向传播...")
        import torch
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 640, 640)
            try:
                outputs = detection_model(dummy_input)
                print("✅ 前向传播成功!")
                
                if isinstance(outputs, (list, tuple)):
                    print(f"   输出数量: {len(outputs)}")
                    for i, out in enumerate(outputs):
                        if hasattr(out, 'shape'):
                            print(f"     输出[{i}]形状: {out.shape}")
                else:
                    print(f"   输出形状: {outputs.shape}")
                    
            except Exception as e:
                print(f"⚠️  前向传播失败: {str(e)}")
                return False
                
        print("\n🎉 所有测试通过! YOLOv8-EdgeAware模型工作正常")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n需要检查配置文件或模块导入")