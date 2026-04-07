#!/usr/bin/env python3
"""
特征可视化演示脚本
展示如何在训练或推理过程中启用特征可视化功能
"""

import torch
import os
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.feature_visualizer import (
    enable_feature_visualization, 
    disable_feature_visualization,
    get_visualization_status
)

def main():
    print("🎨 YOLOv8-EdgeAware 特征可视化演示")
    print("=" * 50)
    
    # 1. 启用特征可视化
    print("✅ 启用特征可视化...")
    enable_feature_visualization(
        save_dir="demo_feature_viz",
        save_every_n_steps=5,  # 每5步保存一次
        modules={
            'fourier_fitting': True,     # 傅里叶特征
            'edge_fusion': True,         # 边缘融合特征
            'sobel_attention': True,     # Sobel注意力特征
            'backbone_features': False   # 暂时关闭骨干网络特征
        },
        max_channels=16,
        batch_idx=0,
        async_save=True
    )
    
    # 2. 检查状态
    status = get_visualization_status()
    print(f"📊 可视化状态: {status}")
    
    # 3. 加载模型
    print("\n🔧 加载EdgeAware模型...")
    try:
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 4. 准备测试数据
    print("\n📸 准备测试图像...")
    test_images = [
        "datasets/test/000002.jpg",
        "datasets/test/000005.jpg", 
        "datasets/test/000019.jpg"
    ]
    
    valid_images = [img for img in test_images if Path(img).exists()]
    if not valid_images:
        print("❌ 未找到测试图像，请检查路径")
        return
        
    print(f"✅ 找到 {len(valid_images)} 张测试图像")
    
    # 5. 运行推理并生成可视化
    print("\n🚀 开始推理和可视化...")
    try:
        for i, img_path in enumerate(valid_images[:2]):  # 只处理前2张图片
            print(f"\n处理图像 {i+1}: {img_path}")
            
            # 执行推理（这会触发可视化）
            results = model(img_path, save=False, verbose=False)
            
            print(f"   ✅ 推理完成，检测到 {len(results[0].boxes) if results[0].boxes is not None else 0} 个目标")
            
            # 检查可视化状态
            status = get_visualization_status()
            print(f"   📊 当前步骤: {status['current_step']}, 队列大小: {status['queue_size']}")
            
    except Exception as e:
        print(f"❌ 推理过程出错: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. 等待异步保存完成
    print("\n⏳ 等待可视化保存完成...")
    import time
    time.sleep(3)
    
    # 7. 检查输出结果
    output_dir = Path("demo_feature_viz")
    if output_dir.exists():
        print(f"\n📁 可视化结果保存在: {output_dir.absolute()}")
        
        # 统计生成的文件
        total_files = 0
        for module_dir in output_dir.iterdir():
            if module_dir.is_dir():
                files = list(module_dir.glob("*.png"))
                print(f"   {module_dir.name}: {len(files)} 个文件")
                total_files += len(files)
        
        print(f"   📊 总计: {total_files} 个可视化文件")
        
        if total_files > 0:
            print("\n🎉 可视化成功! 你可以打开生成的PNG文件查看特征图")
        else:
            print("\n⚠️  未生成可视化文件，可能是步骤间隔设置问题")
    else:
        print(f"\n❌ 输出目录不存在: {output_dir}")
    
    # 8. 禁用可视化
    print("\n🔴 禁用特征可视化...")
    disable_feature_visualization()
    
    print("\n✅ 演示完成!")
    print("\n💡 提示:")
    print("   - 调整 save_every_n_steps 来控制保存频率")
    print("   - 修改 modules 字典来选择要可视化的模块")
    print("   - 查看生成的PNG文件了解模型内部特征")


def demo_training_visualization():
    """演示训练过程中的可视化"""
    print("\n🔥 训练可视化演示")
    print("=" * 30)
    
    # 启用可视化
    enable_feature_visualization(
        save_dir="training_feature_viz",
        save_every_n_steps=10,  # 训练时频率可以低一些
        modules={
            'fourier_fitting': True,
            'edge_fusion': True,
            'sobel_attention': False,  # 训练时可关闭计算密集的模块
            'backbone_features': False
        },
        max_channels=8,  # 训练时减少通道数
        async_save=True
    )
    
    try:
        # 加载模型
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
        
        # 开始训练（只训练1个epoch用于演示）
        print("🎯 开始训练演示...")
        results = model.train(
            data="datasets/safe.yaml",
            epochs=1,
            batch=2,
            imgsz=320,  # 使用较小的图像尺寸
            workers=0,
            device='cpu',
            save=False,
            verbose=False
        )
        
        print("✅ 训练演示完成")
        
    except Exception as e:
        print(f"❌ 训练演示失败: {e}")
    finally:
        disable_feature_visualization()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="特征可视化演示")
    parser.add_argument("--mode", choices=["inference", "training"], 
                       default="inference", help="演示模式")
    
    args = parser.parse_args()
    
    if args.mode == "inference":
        main()
    else:
        demo_training_visualization()
