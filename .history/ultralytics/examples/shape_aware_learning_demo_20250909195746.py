#!/usr/bin/env python3
# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
YOLOv8-EdgeAware 形状感知学习演示
展示如何使用傅里叶级数进行形状感知的多类别物体检测

核心特性：
1. 学习每个物体类别的傅里叶形状特征（形状基因）
2. 结合外观特征和形状特征进行分类
3. 旋转不变的形状学习
4. 可视化形状特征学习过程
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
from typing import Dict, List, Tuple
import argparse

from ultralytics import YOLO
from ultralytics.nn.modules.fourier_shape_classifier import (
    FourierShapePrototype, 
    get_fourier_coeffs_from_global_state
)
from ultralytics.utils.shape_aware_loss import (
    ShapeAwareDetectionLoss,
    FourierShapeLearningScheduler
)


class ShapeAwareLearningDemo:
    """形状感知学习演示类"""
    
    def __init__(self, model_config: str = "yolov8-EdgeAware.yaml", device: str = "auto"):
        """
        初始化演示
        
        Args:
            model_config: 模型配置文件路径
            device: 设备类型
        """
        self.device = self._get_device(device)
        self.model_config = model_config
        self.model = None
        self.shape_prototype = None
        
        # 创建输出目录
        self.output_dir = Path("shape_learning_output")
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"🚀 形状感知学习演示初始化完成")
        print(f"📱 使用设备: {self.device}")
        print(f"📁 输出目录: {self.output_dir}")
        
    def _get_device(self, device: str) -> str:
        """获取可用设备"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def load_model(self, weights: str = None):
        """
        加载形状感知模型
        
        Args:
            weights: 预训练权重路径
        """
        print(f"🔧 加载模型配置: {self.model_config}")
        
        if weights:
            self.model = YOLO(weights)
            print(f"✅ 加载预训练权重: {weights}")
        else:
            self.model = YOLO(self.model_config)
            print(f"✅ 从配置创建新模型")
        
        # 检查模型是否支持形状学习
        if hasattr(self.model.model[-1], 'enable_shape_learning'):
            shape_learning_enabled = self.model.model[-1].enable_shape_learning
            print(f"🧬 形状学习状态: {'启用' if shape_learning_enabled else '禁用'}")
            
            if shape_learning_enabled:
                self.shape_prototype = self.model.model[-1].shape_classifier.shape_prototype
                print(f"🎯 类别数量: {self.shape_prototype.nc}")
                print(f"🌊 傅里叶系数项数: {self.shape_prototype.ft_coef}")
        else:
            print("⚠️  模型不支持形状学习功能")
    
    def demonstrate_shape_prototypes(self):
        """演示形状原型学习"""
        if not self.shape_prototype:
            print("❌ 形状原型未初始化")
            return
            
        print("\n🧬 形状原型分析:")
        
        # 获取所有类别的形状原型
        prototypes = self.shape_prototype.class_prototypes.data  # [nc, ft_length]
        
        # 可视化形状原型
        fig, axes = plt.subplots(2, min(4, self.shape_prototype.nc), figsize=(16, 8))
        if self.shape_prototype.nc == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        elif self.shape_prototype.nc < 4:
            axes = axes[:, :self.shape_prototype.nc]
        
        for class_id in range(min(4, self.shape_prototype.nc)):
            prototype = prototypes[class_id]  # [ft_length]
            
            # 重构傅里叶曲线
            curve_points = self._reconstruct_fourier_curve(prototype.cpu().numpy())
            
            # 绘制原始系数
            axes[0, class_id].bar(range(len(prototype)), prototype.cpu().numpy())
            axes[0, class_id].set_title(f'类别 {class_id} 傅里叶系数')
            axes[0, class_id].set_xlabel('系数索引')
            axes[0, class_id].set_ylabel('系数值')
            
            # 绘制重构的形状
            if len(curve_points) > 0:
                axes[1, class_id].plot(curve_points[:, 0], curve_points[:, 1], 'b-', linewidth=2)
                axes[1, class_id].set_title(f'类别 {class_id} 形状轮廓')
                axes[1, class_id].set_aspect('equal')
                axes[1, class_id].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "shape_prototypes.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ 形状原型可视化已保存到: {self.output_dir}/shape_prototypes.png")
    
    def _reconstruct_fourier_curve(self, fourier_coeffs: np.ndarray, n_points: int = 100) -> np.ndarray:
        """
        从傅里叶系数重构曲线
        
        Args:
            fourier_coeffs: 傅里叶系数 [ft_length]
            n_points: 重构点数
            
        Returns:
            curve_points: 曲线点 [n_points, 2]
        """
        if len(fourier_coeffs) < 2:
            return np.array([])
            
        ft_coef = (len(fourier_coeffs) - 2) // 4
        
        # 提取系数
        a0, c0 = fourier_coeffs[0], fourier_coeffs[1]
        
        # 生成参数t
        t = np.linspace(0, 2*np.pi, n_points)
        
        # 初始化曲线
        x = np.full(n_points, a0)
        y = np.full(n_points, c0)
        
        # 添加傅里叶项
        for k in range(1, ft_coef + 1):
            if 2 + 4*(k-1) + 3 < len(fourier_coeffs):
                ak = fourier_coeffs[2 + 4*(k-1)]
                bk = fourier_coeffs[2 + 4*(k-1) + 1] 
                ck = fourier_coeffs[2 + 4*(k-1) + 2]
                dk = fourier_coeffs[2 + 4*(k-1) + 3]
                
                x += ak * np.cos(k*t) + bk * np.sin(k*t)
                y += ck * np.cos(k*t) + dk * np.sin(k*t)
        
        return np.column_stack([x, y])
    
    def train_with_shape_learning(self, 
                                 data_config: str,
                                 epochs: int = 100,
                                 batch_size: int = 16,
                                 lr: float = 0.001):
        """
        使用形状学习训练模型
        
        Args:
            data_config: 数据配置文件
            epochs: 训练轮数
            batch_size: 批次大小
            lr: 学习率
        """
        if not self.model:
            print("❌ 请先加载模型")
            return
            
        print(f"\n🚀 开始形状感知训练:")
        print(f"📊 数据配置: {data_config}")
        print(f"🔄 训练轮数: {epochs}")
        print(f"📦 批次大小: {batch_size}")
        print(f"📈 学习率: {lr}")
        
        # 创建形状学习调度器
        scheduler = FourierShapeLearningScheduler(
            total_epochs=epochs,
            warmup_epochs=epochs // 5,
            max_ft_weight=1.0,
            max_shape_weight=0.5
        )
        
        # 训练配置
        train_args = {
            'data': data_config,
            'epochs': epochs,
            'batch': batch_size,
            'lr0': lr,
            'device': self.device,
            'project': str(self.output_dir),
            'name': 'shape_learning_training',
            'save_period': 10,
            'plots': True,
            'verbose': True
        }
        
        print("🎯 开始训练...")
        results = self.model.train(**train_args)
        
        print("✅ 训练完成!")
        return results
    
    def analyze_shape_learning_results(self, results_dir: str):
        """分析形状学习结果"""
        results_path = Path(results_dir)
        
        if not results_path.exists():
            print(f"❌ 结果目录不存在: {results_dir}")
            return
            
        print(f"\n📊 分析形状学习结果:")
        
        # 加载训练好的模型
        best_weights = results_path / "weights" / "best.pt"
        if best_weights.exists():
            self.model = YOLO(str(best_weights))
            print(f"✅ 加载最佳权重: {best_weights}")
            
            # 更新形状原型
            if hasattr(self.model.model[-1], 'shape_classifier'):
                self.shape_prototype = self.model.model[-1].shape_classifier.shape_prototype
                
                # 可视化学习到的形状原型
                self.demonstrate_shape_prototypes()
                
                # 分析类别间的形状差异
                self._analyze_shape_differences()
        else:
            print(f"❌ 未找到最佳权重文件")
    
    def _analyze_shape_differences(self):
        """分析不同类别间的形状差异"""
        if not self.shape_prototype:
            return
            
        prototypes = self.shape_prototype.class_prototypes.data.cpu().numpy()  # [nc, ft_length]
        
        print(f"\n🔍 类别形状差异分析:")
        
        # 计算类别间的欧几里得距离
        distances = []
        for i in range(len(prototypes)):
            for j in range(i+1, len(prototypes)):
                dist = np.linalg.norm(prototypes[i] - prototypes[j])
                distances.append((i, j, dist))
                print(f"📏 类别 {i} vs 类别 {j}: 形状距离 = {dist:.4f}")
        
        # 可视化距离矩阵
        if len(prototypes) > 1:
            dist_matrix = np.zeros((len(prototypes), len(prototypes)))
            for i, j, dist in distances:
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
            
            plt.figure(figsize=(8, 6))
            plt.imshow(dist_matrix, cmap='viridis')
            plt.colorbar(label='形状距离')
            plt.title('类别间形状距离矩阵')
            plt.xlabel('类别')
            plt.ylabel('类别')
            
            # 添加数值标注
            for i in range(len(prototypes)):
                for j in range(len(prototypes)):
                    plt.text(j, i, f'{dist_matrix[i,j]:.2f}', 
                           ha='center', va='center', color='white' if dist_matrix[i,j] > np.max(dist_matrix)/2 else 'black')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / "shape_distance_matrix.png", dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"✅ 形状距离矩阵已保存到: {self.output_dir}/shape_distance_matrix.png")
    
    def inference_with_shape_analysis(self, image_path: str):
        """
        带形状分析的推理
        
        Args:
            image_path: 输入图像路径
        """
        if not self.model:
            print("❌ 请先加载模型")
            return
            
        print(f"\n🔍 形状感知推理: {image_path}")
        
        # 进行推理
        results = self.model(image_path, verbose=True)
        
        # 分析检测结果
        for r in results:
            if len(r.boxes) > 0:
                print(f"✅ 检测到 {len(r.boxes)} 个目标")
                
                # 获取傅里叶系数（如果可用）
                fourier_coeffs = get_fourier_coeffs_from_global_state()
                if fourier_coeffs is not None:
                    print(f"🌊 获取到傅里叶系数: {len(fourier_coeffs)} 个")
                    
                    # 可视化检测结果和形状特征
                    self._visualize_detection_with_shapes(r, fourier_coeffs)
                
                # 保存结果
                output_path = self.output_dir / f"detection_result_{Path(image_path).stem}.jpg"
                r.save(filename=output_path)
                print(f"💾 检测结果已保存到: {output_path}")
            else:
                print("❌ 未检测到目标")
    
    def _visualize_detection_with_shapes(self, result, fourier_coeffs):
        """可视化检测结果和形状特征"""
        # 这里可以添加更详细的可视化逻辑
        # 包括傅里叶曲线的绘制、形状特征的展示等
        pass


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLOv8-EdgeAware 形状感知学习演示")
    parser.add_argument("--config", default="yolov8-EdgeAware.yaml", help="模型配置文件")
    parser.add_argument("--weights", help="预训练权重文件")
    parser.add_argument("--data", help="数据配置文件")
    parser.add_argument("--mode", choices=["demo", "train", "analyze", "infer"], 
                       default="demo", help="运行模式")
    parser.add_argument("--image", help="推理图像路径")
    parser.add_argument("--results", help="训练结果目录")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--device", default="auto", help="设备类型")
    
    args = parser.parse_args()
    
    # 创建演示实例
    demo = ShapeAwareLearningDemo(args.config, args.device)
    
    if args.mode == "demo":
        # 演示模式：展示形状原型
        print("🎭 演示模式：展示形状感知学习功能")
        demo.load_model(args.weights)
        demo.demonstrate_shape_prototypes()
        
    elif args.mode == "train":
        # 训练模式
        if not args.data:
            print("❌ 训练模式需要指定 --data 参数")
            return
        
        print("🚀 训练模式：开始形状感知训练")
        demo.load_model(args.weights)
        demo.train_with_shape_learning(args.data, epochs=args.epochs)
        
    elif args.mode == "analyze":
        # 分析模式
        if not args.results:
            print("❌ 分析模式需要指定 --results 参数")
            return
            
        print("📊 分析模式：分析形状学习结果")
        demo.analyze_shape_learning_results(args.results)
        
    elif args.mode == "infer":
        # 推理模式
        if not args.image:
            print("❌ 推理模式需要指定 --image 参数")
            return
            
        print("🔍 推理模式：形状感知检测")
        demo.load_model(args.weights)
        demo.inference_with_shape_analysis(args.image)


if __name__ == "__main__":
    main()
