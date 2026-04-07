#!/usr/bin/env python3
"""
测试不同的配置文件
"""

import sys
from pathlib import Path
import traceback

def test_config(config_path, name):
    """测试单个配置文件"""
    print(f"\n{'='*60}")
    print(f"🧪 测试 {name}")
    print(f"📄 配置: {config_path}")
    print(f"{'='*60}")
    
    try:
        from ultralytics import YOLO
        
        print("⏳ 正在加载模型...")
        model = YOLO(config_path)
        print("✅ 模型加载成功!")
        
        # 检查基本信息
        print(f"   - 任务: {model.task}")
        detect_head = model.model[-1]
        print(f"   - 检测头: {type(detect_head).__name__}")
        print(f"   - 类别数: {detect_head.nc}")
        
        # 测试前向传播
        print("🔄 测试前向传播...")
        import torch
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 640, 640)
            try:
                output = model.model(dummy_input)
                print("✅ 前向传播成功!")
                if isinstance(output, (list, tuple)):
                    print(f"   - 输出: {len(output)} 个tensor")
                    for i, out in enumerate(output):
                        if hasattr(out, 'shape'):
                            print(f"     [{i}] 形状: {out.shape}")
                else:
                    print(f"   - 输出形状: {output.shape}")
            except Exception as e:
                print(f"⚠️  前向传播失败: {str(e)[:100]}...")
                
        return True
        
    except Exception as e:
        print(f"❌ 失败: {e}")
        print("\n📋 详细错误信息:")
        traceback.print_exc()
        return False

def main():
    print("🚀 YOLOv8 配置文件测试")
    
    # 配置文件列表
    configs = [
        ("ultralytics/cfg/models/v8/yolov8-EdgeAware-simple.yaml", "简化版本 (标准模块)"),
        ("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml", "完整版本 (自定义模块)")
    ]
    
    results = []
    for config_path, name in configs:
        if Path(config_path).exists():
            success = test_config(config_path, name)
            results.append((name, success))
        else:
            print(f"❌ 配置文件不存在: {config_path}")
            results.append((name, False))
    
    # 总结
    print(f"\n{'='*60}")
    print("📊 测试结果总结:")
    print(f"{'='*60}")
    for name, success in results:
        status = "✅ 成功" if success else "❌ 失败"
        print(f"   {status} - {name}")
    
    # 建议
    if any(success for _, success in results):
        print(f"\n🎯 可用的配置文件:")
        for name, success in results:
            if success:
                print(f"   - {name}")
    else:
        print(f"\n⚠️  所有配置都失败了，请检查:")
        print("   1. 自定义模块是否正确导入")
        print("   2. YAML 语法是否正确")
        print("   3. 层引用索引是否匹配")

if __name__ == "__main__":
    main()
