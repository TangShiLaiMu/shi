#!/usr/bin/env python3
"""简化的特征可视化测试脚本"""

import sys
import os
sys.path.append(os.getcwd())

from visualize_features import FeatureVisualizer

def main():
    print("🚀 开始特征可视化测试...")
    
    # 参数设置
    image_path = "datasets/test/000002.jpg"
    model_path = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
    save_dir = "feature_visualization_output"
    
    print(f"📸 图像路径: {image_path}")
    print(f"🔧 模型路径: {model_path}")
    print(f"💾 保存目录: {save_dir}")
    
    try:
        # 初始化可视化器
        print("\n🔧 初始化可视化器...")
        visualizer = FeatureVisualizer(model_path, device='cpu')
        
        # 提取特征
        print("\n📊 提取特征...")
        features = visualizer.extract_features(image_path)
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 可视化所有特征
        print("\n🎨 开始可视化...")
        
        if features['fourier_features']:
            print("🌊 可视化傅里叶特征...")
            visualizer.visualize_fourier_features(features['fourier_features'], save_dir)
        
        if features['edge_features']:
            print("🎯 可视化边缘特征...")
            visualizer.visualize_edge_features(features['edge_features'], save_dir)
        
        if features['backbone_features']:
            print("🔧 可视化骨干网络特征...")
            visualizer.visualize_backbone_features(features['backbone_features'], save_dir)
        
        # 创建对比图
        print("📊 创建对比图...")
        visualizer.create_comparison_plot(features['original_image'], features, save_dir)
        
        print("\n✅ 特征可视化完成!")
        print(f"📁 结果保存在: {save_dir}")
        
        # 打印总结
        print(f"\n📊 特征提取总结:")
        print(f"   傅里叶特征: {len(features['fourier_features'])} 个")
        print(f"   边缘特征: {len(features['edge_features'])} 个")
        print(f"   骨干特征: {len(features['backbone_features'])} 个")
        
    except Exception as e:
        print(f"❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
