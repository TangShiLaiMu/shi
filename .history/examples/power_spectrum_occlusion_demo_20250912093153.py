#!/usr/bin/env python3
"""
功率谱遮挡检测演示
展示如何使用傅里叶级数的功率谱来检测物体遮挡并进行形状补全

核心思想：
1. 完整物体的功率谱有特定分布特征
2. 被遮挡物体的功率谱会显著偏离正常模式
3. 根据功率谱异常程度判断是否需要形状补全
4. 遮挡物体进行补全，无遮挡物体保持不变

作者: Ultralytics Team
基于: yolov5-ft-polyiou_simple 思想
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
from pathlib import Path

class PowerSpectrumOcclusionDemo:
    """功率谱遮挡检测演示类"""
    
    def __init__(self, fourier_terms=6):
        """
        初始化演示系统
        
        Args:
            fourier_terms: 傅里叶级数项数
        """
        self.fourier_terms = fourier_terms
        self.ppe_patterns = self._init_ppe_patterns()
        
    def _init_ppe_patterns(self):
        """初始化PPE类别的正常功率谱模式"""
        return {
            'helmet': np.array([0.45, 0.25, 0.15, 0.10, 0.03, 0.02]),
            'vest': np.array([0.40, 0.20, 0.18, 0.12, 0.06, 0.04]),
            'gloves': np.array([0.35, 0.20, 0.15, 0.12, 0.10, 0.08]),
            'goggles': np.array([0.42, 0.23, 0.16, 0.11, 0.05, 0.03]),
            'boots': np.array([0.38, 0.22, 0.17, 0.13, 0.07, 0.03])
        }
    
    def generate_test_shapes(self):
        """生成测试用的形状数据"""
        shapes = {}
        
        # 1. 完整椭圆（模拟安全帽）
        t = np.linspace(0, 2*np.pi, 100)
        helmet_shape = np.column_stack([
            50 + 30*np.cos(t),
            50 + 20*np.sin(t)
        ])
        shapes['helmet_complete'] = helmet_shape
        
        # 2. 被遮挡椭圆（部分缺失）
        mask = (t < np.pi * 1.3) | (t > np.pi * 1.7)  # 移除一部分
        helmet_occluded = helmet_shape[mask]
        shapes['helmet_occluded'] = helmet_occluded
        
        # 3. 完整矩形（模拟安全背心）
        vest_points = []
        # 外轮廓
        for i in range(80):
            if i < 20:  # 上边
                vest_points.append([i*2, 0])
            elif i < 40:  # 右边
                vest_points.append([40, (i-20)*3])
            elif i < 60:  # 下边
                vest_points.append([40-(i-40)*2, 60])
            else:  # 左边
                vest_points.append([0, 60-(i-60)*3])
        shapes['vest_complete'] = np.array(vest_points)
        
        # 4. 被遮挡矩形
        vest_occluded = np.array(vest_points)[::2]  # 稀疏采样模拟遮挡
        shapes['vest_occluded'] = vest_occluded
        
        return shapes
    
    def compute_fourier_coefficients(self, points):
        """计算傅里叶系数"""
        if len(points) < 3:
            return np.zeros(self.fourier_terms * 2)
        
        # 中心化
        center = np.mean(points, axis=0)
        centered_points = points - center
        
        # 转换为复数
        complex_points = centered_points[:, 0] + 1j * centered_points[:, 1]
        
        # 计算傅里叶系数
        N = len(complex_points)
        t = np.linspace(0, 2 * np.pi, N, endpoint=False)
        
        coeffs = np.zeros(self.fourier_terms * 2)
        
        for k in range(self.fourier_terms):
            if k == 0:
                # DC分量
                ak = np.mean(complex_points.real)
                bk = np.mean(complex_points.imag)
            else:
                # 谐波系数
                exp_term = np.exp(-1j * k * t)
                fourier_coeff = np.mean(complex_points * exp_term)
                ak = fourier_coeff.real
                bk = fourier_coeff.imag
            
            coeffs[2*k] = ak
            coeffs[2*k + 1] = bk
        
        return coeffs
    
    def compute_power_spectrum(self, fourier_coeffs):
        """计算功率谱"""
        num_terms = len(fourier_coeffs) // 2
        power_spectrum = np.zeros(num_terms)
        
        for k in range(num_terms):
            ak = fourier_coeffs[2*k]
            bk = fourier_coeffs[2*k + 1]
            power_spectrum[k] = ak**2 + bk**2
        
        # 归一化
        total_power = np.sum(power_spectrum)
        if total_power > 1e-6:
            power_spectrum = power_spectrum / total_power
        
        return power_spectrum, total_power
    
    def detect_occlusion_by_power_spectrum(self, power_spectrum, shape_type='helmet'):
        """基于功率谱检测遮挡"""
        if shape_type not in self.ppe_patterns:
            shape_type = 'helmet'
        
        normal_pattern = self.ppe_patterns[shape_type][:len(power_spectrum)]
        normal_pattern = normal_pattern / np.sum(normal_pattern)  # 归一化
        
        # 1. 功率集中度分析
        low_freq_power = np.sum(power_spectrum[:3])
        ideal_concentration = 0.75
        concentration_score = 1.0 - abs(low_freq_power - ideal_concentration) / ideal_concentration
        concentration_score = max(concentration_score, 0)
        
        # 2. 与正常模式的KL散度
        kl_div = np.sum(power_spectrum * np.log(
            (power_spectrum + 1e-8) / (normal_pattern + 1e-8)
        ))
        pattern_deviation = min(kl_div / 3.0, 1.0)
        
        # 3. 高频噪声检测
        if len(power_spectrum) > 3:
            high_freq_power = np.sum(power_spectrum[3:])
            noise_level = min(high_freq_power / 0.1, 1.0)
        else:
            noise_level = 0.0
        
        # 4. 低频缺失检测
        fundamental_power = power_spectrum[0] + (power_spectrum[1] if len(power_spectrum) > 1 else 0)
        deficiency = max((0.5 - fundamental_power) / 0.5, 0.0)
        
        # 综合评估
        anomaly_score = (
            0.3 * pattern_deviation +
            0.25 * noise_level +
            0.25 * deficiency +
            0.2 * (1.0 - concentration_score)
        )
        
        occlusion_level = min(anomaly_score, 1.0)
        is_occluded = occlusion_level > 0.3
        
        return occlusion_level, is_occluded, {
            'pattern_deviation': pattern_deviation,
            'noise_level': noise_level,
            'deficiency': deficiency,
            'concentration_score': concentration_score
        }
    
    def complete_occluded_shape(self, fourier_coeffs, occlusion_level, shape_type='helmet'):
        """形状补全"""
        completed_coeffs = fourier_coeffs.copy()
        
        # 获取形状先验
        if shape_type == 'helmet':
            # 椭圆先验
            prior = np.array([0.0, 0.0, 0.8, 0.0, 0.6, 0.0, 0.3, 0.0, 0.2, 0.0, 0.1, 0.0])
        elif shape_type == 'vest':
            # 矩形先验
            prior = np.array([0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.3, 0.0])
        else:
            prior = np.zeros_like(fourier_coeffs)
        
        # 调整到当前系数长度
        prior = prior[:len(fourier_coeffs)]
        
        # 根据遮挡程度进行补全
        completion_strength = min(occlusion_level, 0.8)
        
        # 对前6个系数进行先验引导恢复
        for i in range(min(6, len(completed_coeffs), len(prior))):
            if i % 2 == 0:  # 只处理实部系数
                alpha = completion_strength * 0.5
                completed_coeffs[i] = (1 - alpha) * fourier_coeffs[i] + alpha * prior[i]
        
        # 高频平滑
        for i in range(6, len(completed_coeffs)):
            k = (i - 6) // 2 + 3
            decay_factor = np.exp(-completion_strength * k * 0.5)
            completed_coeffs[i] = fourier_coeffs[i] * decay_factor
        
        return completed_coeffs
    
    def reconstruct_shape_from_coefficients(self, fourier_coeffs, num_points=100):
        """从傅里叶系数重建形状"""
        t = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        
        # DC分量
        x = np.full(num_points, fourier_coeffs[0])
        y = np.full(num_points, fourier_coeffs[1])
        
        # 谐波项
        num_terms = len(fourier_coeffs) // 2
        for k in range(1, num_terms):
            ak = fourier_coeffs[2*k]
            bk = fourier_coeffs[2*k + 1]
            
            x += ak * np.cos(k * t) + bk * np.sin(k * t)
            y += ak * np.sin(k * t) - bk * np.cos(k * t)  # 注意符号
        
        return np.column_stack([x, y])
    
    def run_demo(self):
        """运行完整演示"""
        print("🚀 功率谱遮挡检测演示")
        print("=" * 50)
        
        # 生成测试形状
        shapes = self.generate_test_shapes()
        
        # 创建图形
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('功率谱遮挡检测与形状补全演示', fontsize=16)
        
        shape_types = ['helmet', 'vest']
        
        for i, shape_type in enumerate(shape_types):
            complete_key = f'{shape_type}_complete'
            occluded_key = f'{shape_type}_occluded'
            
            for j, (shape_key, shape_name) in enumerate([
                (complete_key, f'完整{shape_type}'),
                (occluded_key, f'被遮挡{shape_type}')
            ]):
                
                points = shapes[shape_key]
                
                # 1. 计算傅里叶系数
                coeffs = self.compute_fourier_coefficients(points)
                
                # 2. 计算功率谱
                power_spectrum, total_power = self.compute_power_spectrum(coeffs)
                
                # 3. 检测遮挡
                occlusion_level, is_occluded, details = self.detect_occlusion_by_power_spectrum(
                    power_spectrum, shape_type
                )
                
                # 4. 决定是否补全
                if is_occluded:
                    completed_coeffs = self.complete_occluded_shape(coeffs, occlusion_level, shape_type)
                    final_coeffs = completed_coeffs
                    action = "已补全"
                    color = 'red'
                else:
                    final_coeffs = coeffs
                    action = "保持不变"
                    color = 'green'
                
                # 5. 重建形状
                reconstructed = self.reconstruct_shape_from_coefficients(final_coeffs)
                
                # 绘制形状
                ax_shape = axes[i, j*2]
                ax_shape.scatter(points[:, 0], points[:, 1], alpha=0.6, s=10, label='原始边缘')
                ax_shape.plot(reconstructed[:, 0], reconstructed[:, 1], 
                            color=color, linewidth=2, label=f'重建形状({action})')
                ax_shape.set_title(f'{shape_name}\n遮挡度: {occlusion_level:.2%}')
                ax_shape.legend()
                ax_shape.grid(True, alpha=0.3)
                ax_shape.set_aspect('equal')
                
                # 绘制功率谱
                ax_power = axes[i, j*2+1]
                frequencies = np.arange(len(power_spectrum))
                
                # 正常模式
                normal_pattern = self.ppe_patterns[shape_type][:len(power_spectrum)]
                normal_pattern = normal_pattern / np.sum(normal_pattern)
                ax_power.bar(frequencies - 0.2, normal_pattern, 0.4, 
                           alpha=0.7, label='正常模式', color='blue')
                
                # 当前功率谱
                ax_power.bar(frequencies + 0.2, power_spectrum, 0.4, 
                           alpha=0.7, label='当前功率谱', color=color)
                
                ax_power.set_title(f'功率谱分析\n异常度: {details["pattern_deviation"]:.3f}')
                ax_power.set_xlabel('频率分量')
                ax_power.set_ylabel('功率比例')
                ax_power.legend()
                ax_power.grid(True, alpha=0.3)
                
                # 打印详细信息
                print(f"\n📊 {shape_name} 分析结果:")
                print(f"   遮挡程度: {occlusion_level:.2%}")
                print(f"   是否遮挡: {'是' if is_occluded else '否'}")
                print(f"   处理动作: {action}")
                print(f"   模式偏差: {details['pattern_deviation']:.3f}")
                print(f"   高频噪声: {details['noise_level']:.3f}")
                print(f"   低频缺失: {details['deficiency']:.3f}")
                print(f"   功率集中度: {details['concentration_score']:.3f}")
        
        plt.tight_layout()
        
        # 保存结果
        output_dir = Path("output/power_spectrum_demo")
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / "power_spectrum_occlusion_demo.png", dpi=300, bbox_inches='tight')
        print(f"\n💾 演示结果已保存到: {output_dir}")
        
        plt.show()
        
        # 总结
        print(f"\n🎯 演示总结:")
        print(f"   傅里叶级数项数: {self.fourier_terms}")
        print(f"   遮挡检测阈值: 30%")
        print(f"   核心思想: 完整物体有规律的功率谱分布")
        print(f"   关键创新: 被遮挡物体的功率谱会显著偏离正常模式")
        print(f"   处理策略: 遮挡→补全，无遮挡→保持不变")


def main():
    """主函数"""
    print("🔬 傅里叶级数功率谱遮挡检测技术演示")
    print("基于您的创新思路：用功率谱差异检测遮挡")
    print("=" * 60)
    
    # 创建演示系统
    demo = PowerSpectrumOcclusionDemo(fourier_terms=6)
    
    # 运行演示
    demo.run_demo()
    
    print("\n✅ 演示完成！")
    print("\n🔬 技术要点:")
    print("   1. 完整物体: 功率谱集中在低频，分布规律")
    print("   2. 遮挡物体: 功率谱异常，高频噪声增多")
    print("   3. 智能处理: 根据功率谱自动判断是否需要补全")
    print("   4. 形状补全: 基于先验知识恢复缺失部分")
    print("   5. 保持原样: 无遮挡物体不做修改")


if __name__ == "__main__":
    main()
