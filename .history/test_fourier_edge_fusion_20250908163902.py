#!/usr/bin/env python3
"""
测试傅里叶级数边缘特征融合功能
验证新的FourierEdgeGenerator与现有EdgeFusion系统的集成
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# 添加项目路径
sys.path.append('.')

from ultralytics.nn.modules.network.fourier_edge_generator import FourierEdgeGenerator, FourierEdgeFeatureExtractor
from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
from ultralytics.nn.modules.network.global_state import global_state

def generate_test_bboxes(num_boxes=5, seed=42):
    """生成测试用的边界框数据"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 生成归一化的边界框 [cx, cy, w, h]
    bboxes = []
    for _ in range(num_boxes):
        cx = np.random.uniform(0.2, 0.8)
        cy = np.random.uniform(0.2, 0.8)
        w = np.random.uniform(0.1, 0.3)
        h = np.random.uniform(0.1, 0.3)
        bboxes.append([cx, cy, w, h])
    
    return torch.tensor(bboxes, dtype=torch.float32)

def test_fourier_edge_generator():
    """测试傅里叶级数边缘特征生成器"""
    print("=== 测试傅里叶级数边缘特征生成器 ===")
    
    # 创建生成器
    generator = FourierEdgeGenerator(ft_terms=8, feature_dim=128)
    
    # 生成测试数据
    bboxes = generate_test_bboxes(3)
    feature_shape = (2, 64, 32, 32)  # [B, C, H, W]
    
    print(f"输入边界框: {bboxes.shape} = {bboxes}")
    print(f"特征图形状: {feature_shape}")
    
    # 前向传播
    masks, features, coeffs = generator(bboxes, feature_shape, return_coeffs=True)
    
    print(f"输出掩膜: {masks.shape}")
    print(f"傅里叶特征: {features.shape}")
    print(f"傅里叶系数: {coeffs.shape}")
    
    # 检查掩膜覆盖率
    for i in range(masks.shape[0]):
        coverage = float(masks[i].sum().item()) / float(masks[i].numel())
        print(f"Batch {i} 掩膜覆盖率: {coverage:.6f}")
    
    return masks, features, coeffs

def test_fourier_edge_feature_extractor():
    """测试傅里叶级数边缘特征提取器"""
    print("\n=== 测试傅里叶级数边缘特征提取器 ===")
    
    # 创建提取器
    extractor = FourierEdgeFeatureExtractor(input_channels=3, ft_terms=8)
    
    # 生成测试数据
    x = torch.randn(2, 3, 64, 64)  # [B, C, H, W]
    bboxes = generate_test_bboxes(4)
    
    print(f"输入特征: {x.shape}")
    print(f"输入边界框: {bboxes.shape}")
    
    # 前向传播
    enhanced_features = extractor(x, bboxes)
    
    print(f"增强特征: {enhanced_features.shape}")
    
    return enhanced_features

def test_integrated_edge_fusion():
    """测试集成的边缘特征融合"""
    print("\n=== 测试集成的边缘特征融合 ===")
    
    # 准备测试环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模拟的边缘特征（类似OptimizedGSCNN_edge的输出）
    edge_features = torch.randn(2, 128, 32, 32, device=device)
    print(f"模拟边缘特征: {edge_features.shape}")
    
    # 存储到全局状态
    global_state.set_edge_features(edge_features)
    
    # 创建EdgeFusion模块
    fusion_module = EdgeFusion(c1=256, edge_ch=128).to(device)
    
    # 创建输入特征
    input_features = torch.randn(2, 256, 32, 32, device=device)
    print(f"输入特征: {input_features.shape}")
    
    # 前向传播
    fusion_module.train()  # 确保在训练模式下
    fused_features = fusion_module(input_features)
    
    print(f"融合后特征: {fused_features.shape}")
    
    # 检查特征变化
    feature_change = torch.norm(fused_features - input_features).item()
    print(f"特征变化幅度: {feature_change:.6f}")
    
    return fused_features

def visualize_fourier_curves():
    """可视化傅里叶曲线重建效果"""
    print("\n=== 可视化傅里叶曲线重建 ===")
    
    # 创建生成器
    generator = FourierEdgeGenerator(ft_terms=8)
    
    # 生成几个不同形状的边界框
    test_cases = [
        [0.3, 0.3, 0.2, 0.1],  # 水平矩形
        [0.7, 0.3, 0.1, 0.3],  # 垂直矩形
        [0.5, 0.7, 0.3, 0.2],  # 正常矩形
    ]
    
    bboxes = torch.tensor(test_cases, dtype=torch.float32)
    
    # 生成傅里叶系数
    coeffs = generator.bbox_to_fourier_coeffs(bboxes)
    
    # 重建曲线
    curve_points = generator.render_fourier_curve(coeffs, (100, 100))
    
    # 可视化
    fig, axes = plt.subplots(1, len(test_cases), figsize=(15, 5))
    if len(test_cases) == 1:
        axes = [axes]
    
    for i, (bbox, points) in enumerate(zip(test_cases, curve_points)):
        ax = axes[i]
        
        # 绘制原始矩形框
        cx, cy, w, h = bbox
        rect_x = [(cx-w/2)*100, (cx+w/2)*100, (cx+w/2)*100, (cx-w/2)*100, (cx-w/2)*100]
        rect_y = [(cy-h/2)*100, (cy-h/2)*100, (cy+h/2)*100, (cy+h/2)*100, (cy-h/2)*100]
        ax.plot(rect_x, rect_y, 'r-', linewidth=2, label='Original bbox')
        
        # 绘制傅里叶重建曲线
        points_np = points.detach().cpu().numpy()
        ax.plot(points_np[:, 0], points_np[:, 1], 'b-', linewidth=2, label='Fourier curve')
        ax.plot(points_np[[0, -1], 0], points_np[[0, -1], 1], 'bo', markersize=4)  # 起始点
        
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # 图像坐标系
        ax.legend()
        ax.set_title(f'Case {i+1}: ({cx:.1f}, {cy:.1f}, {w:.1f}, {h:.1f})')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fourier_curve_reconstruction.png', dpi=150, bbox_inches='tight')
    print("傅里叶曲线重建图保存为: fourier_curve_reconstruction.png")
    plt.show()

def benchmark_performance():
    """性能基准测试"""
    print("\n=== 性能基准测试 ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模块
    generator = FourierEdgeGenerator(ft_terms=8).to(device)
    extractor = FourierEdgeFeatureExtractor(input_channels=3, ft_terms=8).to(device)
    
    # 测试数据
    bboxes = generate_test_bboxes(10).to(device)
    x = torch.randn(4, 3, 128, 128, device=device)
    
    # 预热
    for _ in range(10):
        _ = generator(bboxes, x.shape)
        _ = extractor(x, bboxes)
    
    # 性能测试
    import time
    
    # 测试傅里叶生成器
    start_time = time.time()
    for _ in range(100):
        masks, features = generator(bboxes, x.shape)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    generator_time = (time.time() - start_time) / 100
    
    # 测试特征提取器
    start_time = time.time()
    for _ in range(100):
        enhanced = extractor(x, bboxes)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    extractor_time = (time.time() - start_time) / 100
    
    print(f"傅里叶生成器平均耗时: {generator_time*1000:.2f} ms")
    print(f"特征提取器平均耗时: {extractor_time*1000:.2f} ms")
    
    # 内存使用情况
    if device.type == 'cuda':
        print(f"GPU内存使用: {torch.cuda.memory_allocated()/1024**2:.1f} MB")

def main():
    """主测试函数"""
    print("开始测试傅里叶级数边缘特征融合功能\n")
    
    try:
        # 1. 测试傅里叶边缘生成器
        masks, features, coeffs = test_fourier_edge_generator()
        
        # 2. 测试傅里叶边缘特征提取器
        enhanced_features = test_fourier_edge_feature_extractor()
        
        # 3. 测试集成的边缘特征融合
        fused_features = test_integrated_edge_fusion()
        
        # 4. 可视化傅里叶曲线重建
        visualize_fourier_curves()
        
        # 5. 性能基准测试
        benchmark_performance()
        
        print("\n✅ 所有测试通过！傅里叶级数边缘特征融合功能正常工作。")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
