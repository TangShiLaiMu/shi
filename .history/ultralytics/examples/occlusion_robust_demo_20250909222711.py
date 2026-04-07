#!/usr/bin/env python3
"""
遮挡鲁棒性演示
展示如何利用低阶傅里叶级数减少PPE检测中的遮挡影响
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Dict, List, Tuple
import os

# 添加项目路径
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics.nn.modules.occlusion_robust import OcclusionRobustLoss, ShapeCompletor


class PPEOcclusionDemo:
    """PPE遮挡检测演示类"""
    
    def __init__(self):
        self.class_names = ['safety_helmet', 'safety_vest', 'gloves', 'goggles', 'protective_clothing']
        self.colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255)]
        
        # 初始化遮挡鲁棒性模型
        self.occlusion_loss = OcclusionRobustLoss(ft_coef=2, shape_prior_weight=0.6)
        self.shape_completor = ShapeCompletor(ft_coef=2)
        
    def generate_sample_data(self, batch_size: int = 8) -> Dict:
        """生成PPE检测的示例数据"""
        
        # 创建模拟的PPE边界框
        bboxes = []
        classes = []
        fourier_coeffs = []
        
        for i in range(batch_size):
            # 随机选择PPE类型
            class_id = np.random.randint(0, 5)
            classes.append(class_id)
            
            # 生成随机边界框
            cx, cy = np.random.uniform(100, 500, 2)  # 中心点
            w, h = self.get_typical_size(class_id)  # 根据类型获取典型尺寸
            
            # 添加随机变化
            w *= np.random.uniform(0.8, 1.2)
            h *= np.random.uniform(0.8, 1.2)
            
            bbox = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
            bboxes.append(bbox)
            
            # 生成对应的傅里叶系数
            coeffs = self.bbox_to_fourier(bbox, class_id)
            fourier_coeffs.append(coeffs)
        
        return {
            'bboxes': torch.tensor(bboxes, dtype=torch.float32),
            'classes': torch.tensor(classes, dtype=torch.long),
            'fourier_coeffs': torch.stack(fourier_coeffs),
            'batch_size': batch_size
        }
    
    def get_typical_size(self, class_id: int) -> Tuple[float, float]:
        """根据PPE类型返回典型尺寸"""
        typical_sizes = {
            0: (50, 45),    # safety_helmet: 近似圆形
            1: (80, 120),   # safety_vest: 矩形，较高
            2: (40, 60),    # gloves: 椭圆形，手指方向
            3: (90, 30),    # goggles: 横向椭圆
            4: (100, 150),  # protective_clothing: 较大矩形
        }
        return typical_sizes.get(class_id, (60, 80))
    
    def bbox_to_fourier(self, bbox: List[float], class_id: int) -> torch.Tensor:
        """将边界框转换为傅里叶系数"""
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
        
        # 创建2项傅里叶级数: [a0, c0, a1, b1, c1, d1]
        coeffs = torch.zeros(6)
        
        # 质心
        coeffs[0] = cx
        coeffs[1] = cy
        
        # 第1项：基本形状
        if class_id == 0:  # helmet: 圆形
            coeffs[2] = w / 2  # a1
            coeffs[3] = 0      # b1
            coeffs[4] = h / 2  # c1 
            coeffs[5] = 0      # d1
        elif class_id == 1:  # vest: 矩形
            coeffs[2] = w / 2
            coeffs[3] = 0
            coeffs[4] = h / 2
            coeffs[5] = 0
        elif class_id == 2:  # gloves: 椭圆
            coeffs[2] = w / 2
            coeffs[3] = 0
            coeffs[4] = h / 2  
            coeffs[5] = 0
        elif class_id == 3:  # goggles: 横椭圆
            coeffs[2] = w / 2
            coeffs[3] = 0
            coeffs[4] = h / 2
            coeffs[5] = 0
        else:  # clothing: 大矩形
            coeffs[2] = w / 2
            coeffs[3] = 0
            coeffs[4] = h / 2
            coeffs[5] = 0
        
        return coeffs
    
    def simulate_occlusion(self, data: Dict, occlusion_ratio: float = 0.5) -> Dict:
        """模拟遮挡情况"""
        batch_size = data['batch_size']
        
        # 创建遮挡掩码
        occlusion_mask = torch.rand(batch_size) < occlusion_ratio
        
        # 对被遮挡的样本添加噪声
        occluded_coeffs = data['fourier_coeffs'].clone()
        for i in range(batch_size):
            if occlusion_mask[i]:
                # 模拟局部信息丢失：高阶项添加噪声
                noise = torch.randn_like(occluded_coeffs[i]) * 0.1
                occluded_coeffs[i] += noise
                
                # 质心位置可能偏移
                occluded_coeffs[i, :2] += torch.randn(2) * 5
        
        data['occluded_coeffs'] = occluded_coeffs
        data['occlusion_mask'] = occlusion_mask
        return data
    
    def demonstrate_occlusion_robustness(self):
        """演示遮挡鲁棒性"""
        print("🎯 PPE遮挡鲁棒性演示")
        print("=" * 50)
        
        # 1. 生成测试数据
        print("📊 1. 生成PPE测试数据...")
        data = self.generate_sample_data(batch_size=6)
        
        # 2. 模拟遮挡
        print("🎭 2. 模拟遮挡场景...")
        data = self.simulate_occlusion(data, occlusion_ratio=0.5)
        
        # 3. 计算遮挡鲁棒性损失
        print("📐 3. 计算遮挡鲁棒性损失...")
        
        losses = self.occlusion_loss(
            data['occluded_coeffs'],  # 被遮挡的预测
            data['fourier_coeffs'],   # 真实值
            data['classes'],
            data['occlusion_mask']
        )
        
        print(f"   总损失: {losses['total_loss']:.4f}")
        print(f"   形状先验损失: {losses['shape_prior_loss']:.4f}")
        print(f"   旋转不变损失: {losses['rotation_loss']:.4f}")
        print(f"   形状补全损失: {losses['completion_loss']:.4f}")
        
        # 4. 形状补全演示
        print("🔧 4. 形状补全演示...")
        
        # 创建置信度掩码（模拟部分信息可信）
        confidence_mask = torch.rand_like(data['occluded_coeffs']) > 0.3
        
        # 进行形状补全
        completed_coeffs = self.shape_completor(
            data['occluded_coeffs'],
            data['classes'],
            confidence_mask
        )
        
        # 计算补全前后的误差
        original_error = torch.mean((data['occluded_coeffs'] - data['fourier_coeffs'])**2)
        completed_error = torch.mean((completed_coeffs - data['fourier_coeffs'])**2)
        
        print(f"   补全前误差: {original_error:.4f}")
        print(f"   补全后误差: {completed_error:.4f}")
        print(f"   改善程度: {(original_error - completed_error) / original_error * 100:.1f}%")
        
        # 5. 可视化结果
        print("📊 5. 可视化结果...")
        self.visualize_results(data, completed_coeffs)
        
        return {
            'losses': losses,
            'improvement': (original_error - completed_error) / original_error * 100,
            'data': data
        }
    
    def visualize_results(self, data: Dict, completed_coeffs: torch.Tensor):
        """可视化遮挡鲁棒性结果"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('PPE遮挡鲁棒性演示结果', fontsize=16)
        
        batch_size = min(6, data['batch_size'])
        
        for i in range(batch_size):
            row = i // 3
            col = i % 3
            ax = axes[row, col]
            
            class_id = data['classes'][i].item()
            class_name = self.class_names[class_id]
            is_occluded = data['occlusion_mask'][i].item()
            
            # 绘制形状轮廓
            original = self.fourier_to_contour(data['fourier_coeffs'][i])
            occluded = self.fourier_to_contour(data['occluded_coeffs'][i])
            completed = self.fourier_to_contour(completed_coeffs[i])
            
            ax.plot(original[:, 0], original[:, 1], 'g-', linewidth=2, label='原始', alpha=0.8)
            ax.plot(occluded[:, 0], occluded[:, 1], 'r--', linewidth=2, label='遮挡后', alpha=0.8)
            ax.plot(completed[:, 0], completed[:, 1], 'b:', linewidth=2, label='补全后', alpha=0.8)
            
            ax.set_title(f'{class_name}\n{"遮挡" if is_occluded else "正常"}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig('ppe_occlusion_demo.png', dpi=300, bbox_inches='tight')
        print("   可视化结果已保存为: ppe_occlusion_demo.png")
        
    def fourier_to_contour(self, coeffs: torch.Tensor, n_points: int = 100) -> np.ndarray:
        """从傅里叶系数生成轮廓点"""
        a0, c0, a1, b1, c1, d1 = coeffs.detach().numpy()
        
        t = np.linspace(0, 2*np.pi, n_points)
        
        # 傅里叶级数重建
        x = a0 + a1 * np.cos(t) + b1 * np.sin(t)
        y = c0 + c1 * np.cos(t) + d1 * np.sin(t)
        
        return np.column_stack([x, y])
    
    def analyze_class_performance(self, results: Dict):
        """分析各PPE类别的遮挡鲁棒性表现"""
        print("\n📊 各PPE类别遮挡鲁棒性分析：")
        print("-" * 40)
        
        data = results['data']
        
        for class_id in range(5):
            class_mask = data['classes'] == class_id
            if class_mask.sum() > 0:
                class_name = self.class_names[class_id]
                
                # 计算该类别的遮挡率
                class_occluded = data['occlusion_mask'][class_mask].float().mean()
                
                print(f"{class_name:20s}: 遮挡率 {class_occluded:.1%}")
        
        print("\n🔍 遮挡鲁棒性关键特征：")
        print("1. 质心坐标 (a0, c0): 全局位置信息，遮挡影响最小")
        print("2. 第1项系数 (a1,b1,c1,d1): 基本形状，对局部遮挡鲁棒")
        print("3. 形状先验: 利用各PPE类别的典型形状知识")
        print("4. 旋转不变性: 适应PPE的不同朝向")


def main():
    """主演示函数"""
    demo = PPEOcclusionDemo()
    
    # 运行演示
    results = demo.demonstrate_occlusion_robustness()
    
    # 分析结果
    demo.analyze_class_performance(results)
    
    print(f"\n🎉 演示完成！")
    print(f"💡 低阶傅里叶级数提升了 {results['improvement']:.1f}% 的遮挡鲁棒性")
    
    return results


if __name__ == "__main__":
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    results = main()
