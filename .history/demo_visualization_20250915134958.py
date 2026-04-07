# 演示版可视化工具
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

def create_demo_visualization():
    """创建演示可视化"""
    print("🎨 创建YOLOv8-EdgeAware特征可视化演示...")
    
    # 创建保存目录
    save_dir = Path('demo_features')
    save_dir.mkdir(exist_ok=True)
    
    # 1. 模拟傅里叶特征
    print("🌊 生成傅里叶特征演示...")
    fourier_features = generate_fourier_like_features()
    save_feature_visualization(fourier_features, "傅里叶特征", save_dir / "fourier_features.png")
    
    # 2. 模拟边缘特征
    print("🎯 生成边缘特征演示...")
    edge_features = generate_edge_like_features()
    save_feature_visualization(edge_features, "边缘特征", save_dir / "edge_features.png")
    
    # 3. 模拟骨干特征
    print("🔧 生成骨干网络特征演示...")
    backbone_features = generate_backbone_like_features()
    save_feature_visualization(backbone_features, "骨干网络特征", save_dir / "backbone_features.png")
    
    # 4. 创建对比图
    create_comparison_demo(save_dir)
    
    print(f"✅ 演示可视化完成! 查看 {save_dir}/ 目录")

def generate_fourier_like_features():
    """生成类似傅里叶特征的数据"""
    # 模拟傅里叶级数的特征图
    features = []
    
    for i in range(8):  # 8个通道
        # 创建复杂的波形模式
        x = np.linspace(0, 4*np.pi, 64)
        y = np.linspace(0, 4*np.pi, 64)
        X, Y = np.meshgrid(x, y)
        
        # 不同频率的傅里叶分量
        freq = i + 1
        feature = np.sin(freq * X) * np.cos(freq * Y) + 0.5 * np.sin(2*freq * X)
        feature += 0.3 * np.random.randn(64, 64)  # 添加噪声
        
        # 添加一些几何结构
        center = (32, 32)
        radius = 20 + i * 2
        for x_idx in range(64):
            for y_idx in range(64):
                dist = np.sqrt((x_idx - center[0])**2 + (y_idx - center[1])**2)
                if abs(dist - radius) < 2:
                    feature[y_idx, x_idx] += 1.0
        
        features.append(feature)
    
    return np.array(features)

def generate_edge_like_features():
    """生成类似边缘特征的数据"""
    # 模拟边缘检测的特征图
    features = []
    
    for i in range(8):
        # 创建基础形状
        feature = np.zeros((64, 64))
        
        # 添加不同方向的边缘
        if i % 4 == 0:  # 垂直边缘
            feature[:, 20:22] = 1.0
            feature[:, 40:42] = 1.0
        elif i % 4 == 1:  # 水平边缘
            feature[20:22, :] = 1.0
            feature[40:42, :] = 1.0
        elif i % 4 == 2:  # 对角线边缘
            for j in range(64):
                if 20 <= j <= 44:
                    feature[j, j] = 1.0
        else:  # 圆形边缘
            center = (32, 32)
            radius = 15
            for x_idx in range(64):
                for y_idx in range(64):
                    dist = np.sqrt((x_idx - center[0])**2 + (y_idx - center[1])**2)
                    if abs(dist - radius) < 1:
                        feature[y_idx, x_idx] = 1.0
        
        # 应用高斯模糊模拟实际的边缘检测
        feature = cv2.GaussianBlur(feature, (3, 3), 1.0)
        
        # 添加噪声
        feature += 0.1 * np.random.randn(64, 64)
        
        features.append(feature)
    
    return np.array(features)

def generate_backbone_like_features():
    """生成类似骨干网络特征的数据"""
    # 模拟深度网络的特征图
    features = []
    
    for i in range(8):
        # 创建多尺度特征
        feature = np.zeros((64, 64))
        
        # 添加不同尺度的激活区域
        for scale in range(1, 4):
            size = 8 * scale
            x_start = np.random.randint(0, 64 - size)
            y_start = np.random.randint(0, 64 - size)
            
            # 创建激活区域
            activation = np.random.rand() * 2 - 1  # -1到1的随机值
            feature[y_start:y_start+size, x_start:x_start+size] += activation
        
        # 添加一些纹理
        noise_pattern = np.random.randn(64, 64) * 0.3
        feature += noise_pattern
        
        # 应用激活函数
        feature = np.maximum(0, feature)  # ReLU
        
        features.append(feature)
    
    return np.array(features)

def save_feature_visualization(features, title, save_path):
    """保存特征可视化"""
    num_features = features.shape[0]
    
    # 创建子图
    cols = 4
    rows = 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 8))
    fig.suptitle(f'{title} 可视化\n形状: {features.shape}', fontsize=16, fontweight='bold')
    
    for i in range(rows * cols):
        row, col = i // cols, i % cols
        ax = axes[row, col]
        
        if i < num_features:
            # 显示特征图
            feature_map = features[i]
            
            # 归一化到0-1
            fmin, fmax = feature_map.min(), feature_map.max()
            if fmax > fmin:
                feature_map = (feature_map - fmin) / (fmax - fmin)
            
            im = ax.imshow(feature_map, cmap='viridis', aspect='auto')
            ax.set_title(f'通道 {i}', fontsize=10)
            ax.axis('off')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  💾 保存: {save_path}")

def create_comparison_demo(save_dir):
    """创建对比演示图"""
    print("📊 创建特征对比图...")
    
    # 读取测试图像
    if Path('test_edge_image.jpg').exists():
        img = cv2.imread('test_edge_image.jpg')
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        # 创建一个演示图像
        img_rgb = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.rectangle(img_rgb, (100, 100), (500, 300), (0, 255, 0), 3)
        cv2.circle(img_rgb, (400, 400), 80, (255, 0, 0), 3)
        cv2.ellipse(img_rgb, (300, 500), (120, 60), 30, 0, 360, (0, 0, 255), 2)
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 原图
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('原始图像', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 生成并显示代表性特征
    feature_types = [
        ('骨干特征', generate_backbone_like_features()),
        ('边缘特征', generate_edge_like_features()),
        ('傅里叶特征', generate_fourier_like_features())
    ]
    
    for idx, (feat_name, features) in enumerate(feature_types):
        # 上排：显示第一个通道
        feature_0 = features[0]
        feature_0_norm = (feature_0 - feature_0.min()) / (feature_0.max() - feature_0.min())
        
        im1 = axes[0, idx + 1].imshow(feature_0_norm, cmap='viridis')
        axes[0, idx + 1].set_title(f'{feat_name} (通道0)', fontsize=12, fontweight='bold')
        axes[0, idx + 1].axis('off')
        plt.colorbar(im1, ax=axes[0, idx + 1], fraction=0.046, pad=0.04)
        
        # 下排：显示第二个通道
        if len(features) > 1:
            feature_1 = features[1]
            feature_1_norm = (feature_1 - feature_1.min()) / (feature_1.max() - feature_1.min())
            
            im2 = axes[1, idx + 1].imshow(feature_1_norm, cmap='viridis')
            axes[1, idx + 1].set_title(f'{feat_name} (通道1)', fontsize=12, fontweight='bold')
            axes[1, idx + 1].axis('off')
            plt.colorbar(im2, ax=axes[1, idx + 1], fraction=0.046, pad=0.04)
        else:
            axes[1, idx + 1].axis('off')
    
    # 下排第一个：创建边缘检测演示
    if Path('test_edge_image.jpg').exists():
        img_gray = cv2.cvtColor(cv2.imread('test_edge_image.jpg'), cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(img_gray, 50, 150)
        axes[1, 0].imshow(edges, cmap='gray')
        axes[1, 0].set_title('边缘检测演示', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
    else:
        axes[1, 0].axis('off')
    
    plt.suptitle('YOLOv8-EdgeAware 双检测头特征可视化演示', fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / 'feature_comparison_demo.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  📊 对比图保存: {save_path}")

def create_architecture_diagram():
    """创建架构示意图"""
    print("🏗️ 创建架构示意图...")
    
    save_dir = Path('demo_features')
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # 定义架构层
    layers = [
        {"name": "输入图像", "pos": (1, 9), "color": "lightblue", "type": "input"},
        {"name": "OptimizedGSCNN_edge\n边缘特征提取", "pos": (3, 9), "color": "lightgreen", "type": "edge"},
        {"name": "backbone\nP3, P4, P5", "pos": (5, 9), "color": "lightcoral", "type": "backbone"},
        {"name": "FourierFittingLayer\n傅里叶级数拟合", "pos": (7, 8), "color": "gold", "type": "fourier"},
        {"name": "EdgeFusion\n边缘特征融合", "pos": (7, 6), "color": "lightgreen", "type": "edge"},
        {"name": "标准检测头\nDetect", "pos": (9, 7), "color": "lightblue", "type": "detect"},
        {"name": "傅里叶检测头\nFourierDetect", "pos": (9, 5), "color": "gold", "type": "fourier"}
    ]
    
    # 绘制模块
    for layer in layers:
        x, y = layer["pos"]
        color = layer["color"]
        
        # 创建矩形
        rect = plt.Rectangle((x-0.4, y-0.3), 0.8, 0.6, 
                           facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        
        # 添加文本
        ax.text(x, y, layer["name"], ha='center', va='center', 
               fontsize=10, fontweight='bold', wrap=True)
    
    # 绘制连接线
    connections = [
        ((1, 9), (3, 9)),  # 输入 -> 边缘提取
        ((3, 9), (5, 9)),  # 边缘提取 -> backbone
        ((5, 9), (7, 8)),  # backbone -> 傅里叶拟合
        ((5, 9), (7, 6)),  # backbone -> 边缘融合
        ((7, 6), (9, 7)),  # 边缘融合 -> 标准检测
        ((7, 8), (9, 5)),  # 傅里叶拟合 -> 傅里叶检测
    ]
    
    for start, end in connections:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=2, color='darkblue'))
    
    # 添加标题和标签
    ax.set_xlim(0, 10)
    ax.set_ylim(4, 10)
    ax.set_title('YOLOv8-EdgeAware 双检测头架构', fontsize=16, fontweight='bold', pad=20)
    
    # 添加图例
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='lightblue', label='标准YOLO组件'),
        plt.Rectangle((0,0),1,1, facecolor='lightgreen', label='边缘感知组件'),
        plt.Rectangle((0,0),1,1, facecolor='gold', label='傅里叶组件'),
        plt.Rectangle((0,0),1,1, facecolor='lightcoral', label='骨干网络')
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    ax.axis('off')
    plt.tight_layout()
    
    save_path = save_dir / 'architecture_diagram.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  🏗️ 架构图保存: {save_path}")

if __name__ == '__main__':
    print("="*70)
    print("🎨 YOLOv8-EdgeAware 双检测头特征可视化演示")
    print("="*70)
    
    create_demo_visualization()
    create_architecture_diagram()
    
    print("\n✅ 演示可视化完成!")
    print("📁 查看结果目录: demo_features/")
    print("="*70)
