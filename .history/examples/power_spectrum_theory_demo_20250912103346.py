#!/usr/bin/env python3
"""
功率谱异常度计算原理演示
详细解释边缘图的频域特性和异常度计算方法

核心问题解答：
1. 功率谱异常度是怎么计算的？
2. 一个边缘图是怎么同时拥有高中低的频域的？

作者: Ultralytics Team
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from matplotlib.patches import Rectangle
import matplotlib.patches as patches

class PowerSpectrumTheoryDemo:
    """功率谱理论演示类"""
    
    def __init__(self):
        """初始化演示系统"""
        self.fourier_terms = 6
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        
    def demonstrate_frequency_generation(self):
        """演示边缘图如何产生不同频域成分"""
        
        print("🔬 演示：边缘图的频域特性生成机制")
        print("=" * 60)
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        fig.suptitle('边缘图频域特性生成机制', fontsize=16, fontweight='bold')
        
        # 1. 完整圆形（理想情况）
        self._demo_complete_circle(axes[0, :])
        
        # 2. 被遮挡圆形（产生高频）
        self._demo_occluded_circle(axes[1, :])
        
        # 3. 破碎边缘（噪声频域）
        self._demo_fragmented_edges(axes[2, :])
        
        plt.tight_layout()
        plt.show()
        
        self._explain_frequency_generation()
    
    def _demo_complete_circle(self, axes):
        """演示完整圆形的频域特性"""
        # 生成完整圆形
        t = np.linspace(0, 2*np.pi, 100)
        x = 50 + 30*np.cos(t)
        y = 50 + 30*np.sin(t)
        points = np.column_stack([x, y])
        
        # 计算傅里叶系数和功率谱
        coeffs = self._compute_fourier_coefficients(points)
        power_spectrum = self._compute_power_spectrum(coeffs)
        
        # 绘制形状
        axes[0].plot(x, y, 'b-', linewidth=2, label='完整圆形')
        axes[0].scatter(x[::10], y[::10], c='blue', s=20)
        axes[0].set_title('完整圆形边缘\n(低频主导)', fontweight='bold')
        axes[0].set_aspect('equal')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 绘制功率谱
        frequencies = np.arange(len(power_spectrum))
        bars = axes[1].bar(frequencies, power_spectrum, alpha=0.8, color='blue')
        axes[1].set_title('功率谱：低频集中\nDC+1次谐波占主导', fontweight='bold')
        axes[1].set_xlabel('频率分量')
        axes[1].set_ylabel('功率比例')
        axes[1].grid(True, alpha=0.3)
        
        # 标注关键频率
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0.05:
                axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # 绘制傅里叶重建的不同频率成分
        self._plot_frequency_components(axes[2], coeffs, 'complete')
        
        # 频域分析
        self._analyze_frequency_content(axes[3], power_spectrum, 'complete')
    
    def _demo_occluded_circle(self, axes):
        """演示被遮挡圆形的频域特性"""
        # 生成被遮挡圆形（移除一部分）
        t = np.linspace(0, 2*np.pi, 100)
        x = 50 + 30*np.cos(t)
        y = 50 + 30*np.sin(t)
        
        # 创建遮挡：移除30-150度的部分
        mask = (t < np.pi/6) | (t > 5*np.pi/6)
        x_occluded = x[mask]
        y_occluded = y[mask]
        points = np.column_stack([x_occluded, y_occluded])
        
        # 计算傅里叶系数和功率谱
        coeffs = self._compute_fourier_coefficients(points)
        power_spectrum = self._compute_power_spectrum(coeffs)
        
        # 绘制形状
        axes[0].plot(x_occluded, y_occluded, 'r-', linewidth=2, label='被遮挡圆形')
        axes[0].scatter(x_occluded[::5], y_occluded[::5], c='red', s=20)
        # 显示遮挡区域
        t_missing = t[(t >= np.pi/6) & (t <= 5*np.pi/6)]
        x_missing = 50 + 30*np.cos(t_missing)
        y_missing = 50 + 30*np.sin(t_missing)
        axes[0].plot(x_missing, y_missing, 'r--', alpha=0.5, linewidth=2, label='遮挡部分')
        axes[0].set_title('被遮挡圆形\n(产生高频成分)', fontweight='bold')
        axes[0].set_aspect('equal')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 绘制功率谱
        frequencies = np.arange(len(power_spectrum))
        bars = axes[1].bar(frequencies, power_spectrum, alpha=0.8, color='red')
        axes[1].set_title('功率谱：高频增多\n遮挡→边缘不连续→高频', fontweight='bold')
        axes[1].set_xlabel('频率分量')
        axes[1].set_ylabel('功率比例')
        axes[1].grid(True, alpha=0.3)
        
        # 标注关键频率
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0.03:
                axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.005,
                           f'{height:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # 绘制傅里叶重建的不同频率成分
        self._plot_frequency_components(axes[2], coeffs, 'occluded')
        
        # 频域分析
        self._analyze_frequency_content(axes[3], power_spectrum, 'occluded')
    
    def _demo_fragmented_edges(self, axes):
        """演示破碎边缘的频域特性"""
        # 生成破碎边缘（随机缺失点）
        t = np.linspace(0, 2*np.pi, 100)
        x = 50 + 30*np.cos(t)
        y = 50 + 30*np.sin(t)
        
        # 随机移除40%的点（模拟严重遮挡/破碎）
        keep_mask = np.random.rand(len(t)) > 0.4
        x_fragmented = x[keep_mask]
        y_fragmented = y[keep_mask]
        points = np.column_stack([x_fragmented, y_fragmented])
        
        # 计算傅里叶系数和功率谱
        coeffs = self._compute_fourier_coefficients(points)
        power_spectrum = self._compute_power_spectrum(coeffs)
        
        # 绘制形状
        axes[0].scatter(x_fragmented, y_fragmented, c='orange', s=30, alpha=0.7, label='破碎边缘')
        # 显示缺失的点
        axes[0].scatter(x[~keep_mask], y[~keep_mask], c='gray', s=10, alpha=0.3, marker='x', label='缺失点')
        axes[0].set_title('破碎边缘\n(高频噪声主导)', fontweight='bold')
        axes[0].set_aspect('equal')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 绘制功率谱
        frequencies = np.arange(len(power_spectrum))
        bars = axes[1].bar(frequencies, power_spectrum, alpha=0.8, color='orange')
        axes[1].set_title('功率谱：高频噪声\n破碎→随机性→全频带', fontweight='bold')
        axes[1].set_xlabel('频率分量')
        axes[1].set_ylabel('功率比例')
        axes[1].grid(True, alpha=0.3)
        
        # 标注关键频率
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0.02:
                axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.003,
                           f'{height:.1%}', ha='center', va='bottom', fontweight='bold')
        
        # 绘制傅里叶重建的不同频率成分
        self._plot_frequency_components(axes[2], coeffs, 'fragmented')
        
        # 频域分析
        self._analyze_frequency_content(axes[3], power_spectrum, 'fragmented')
    
    def _plot_frequency_components(self, ax, coeffs, case_type):
        """绘制傅里叶重建的不同频率成分"""
        t = np.linspace(0, 2*np.pi, 100)
        
        colors = ['black', 'blue', 'green', 'red', 'purple', 'brown']
        labels = ['DC分量', '1次谐波', '2次谐波', '3次谐波', '4次谐波', '5次谐波']
        
        # DC分量（质心）
        x_dc = np.full_like(t, coeffs[0])
        y_dc = np.full_like(t, coeffs[1])
        
        # 累积重建
        x_total = x_dc.copy()
        y_total = y_dc.copy()
        
        for k in range(1, min(len(coeffs)//2, 6)):
            ak, bk = coeffs[2*k], coeffs[2*k+1]
            
            # k次谐波成分
            x_k = ak * np.cos(k * t) + bk * np.sin(k * t)
            y_k = ak * np.sin(k * t) - bk * np.cos(k * t)
            
            # 累积
            x_total += x_k
            y_total += y_k
            
            # 绘制累积重建
            alpha = 0.3 + 0.1 * (6 - k)
            ax.plot(x_total, y_total, color=colors[k], alpha=alpha, 
                   linewidth=1, label=f'累积到{k}次谐波')
        
        ax.set_title(f'傅里叶重建过程\n({case_type})', fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    def _analyze_frequency_content(self, ax, power_spectrum, case_type):
        """分析频域内容"""
        frequencies = np.arange(len(power_spectrum))
        
        # 分类频段
        low_freq = power_spectrum[:2]  # DC + 1次谐波
        mid_freq = power_spectrum[2:4] if len(power_spectrum) > 2 else []
        high_freq = power_spectrum[4:] if len(power_spectrum) > 4 else []
        
        # 计算能量比例
        total_power = np.sum(power_spectrum)
        low_ratio = np.sum(low_freq) / total_power if total_power > 0 else 0
        mid_ratio = np.sum(mid_freq) / total_power if total_power > 0 else 0
        high_ratio = np.sum(high_freq) / total_power if total_power > 0 else 0
        
        # 绘制饼图
        ratios = [low_ratio, mid_ratio, high_ratio]
        labels = ['低频\n(主要形状)', '中频\n(细节)', '高频\n(噪声/边缘)']
        colors = ['blue', 'green', 'red']
        
        # 过滤掉为0的部分
        non_zero_ratios = []
        non_zero_labels = []
        non_zero_colors = []
        for i, ratio in enumerate(ratios):
            if ratio > 0.01:  # 只显示>1%的部分
                non_zero_ratios.append(ratio)
                non_zero_labels.append(labels[i])
                non_zero_colors.append(colors[i])
        
        if non_zero_ratios:
            wedges, texts, autotexts = ax.pie(non_zero_ratios, labels=non_zero_labels, 
                                             colors=non_zero_colors, autopct='%1.1f%%',
                                             startangle=90, textprops={'fontsize': 9})
        
        ax.set_title(f'频域能量分布\n({case_type})', fontweight='bold')
    
    def demonstrate_anomaly_calculation(self):
        """演示功率谱异常度计算方法"""
        
        print("\n🧮 演示：功率谱异常度计算方法")
        print("=" * 60)
        
        # 创建三种典型情况
        cases = {
            'normal': {
                'name': '正常安全帽',
                'power_spectrum': np.array([0.45, 0.25, 0.15, 0.10, 0.03, 0.02]),
                'color': 'blue'
            },
            'mild_occlusion': {
                'name': '轻微遮挡',
                'power_spectrum': np.array([0.38, 0.22, 0.18, 0.12, 0.06, 0.04]),
                'color': 'orange'
            },
            'severe_occlusion': {
                'name': '严重遮挡',
                'power_spectrum': np.array([0.25, 0.20, 0.15, 0.15, 0.12, 0.13]),
                'color': 'red'
            }
        }
        
        # 正常模式（安全帽）
        normal_pattern = np.array([0.45, 0.25, 0.15, 0.10, 0.03, 0.02])
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('功率谱异常度计算详解', fontsize=16, fontweight='bold')
        
        results = {}
        
        for i, (case_key, case_data) in enumerate(cases.items()):
            spectrum = case_data['power_spectrum']
            color = case_data['color']
            name = case_data['name']
            
            # 计算四个指标
            concentration = self._calc_power_concentration(spectrum)
            pattern_dev = self._calc_pattern_deviation(spectrum, normal_pattern)
            high_freq_noise = self._calc_high_frequency_noise(spectrum)
            low_freq_def = self._calc_low_frequency_deficiency(spectrum)
            
            # 计算综合异常度
            anomaly_score = (
                0.3 * pattern_dev +
                0.25 * high_freq_noise +
                0.25 * low_freq_def +
                0.2 * (1.0 - concentration)
            )
            
            results[case_key] = {
                'concentration': concentration,
                'pattern_deviation': pattern_dev,
                'high_freq_noise': high_freq_noise,
                'low_freq_deficiency': low_freq_def,
                'anomaly_score': anomaly_score
            }
            
            # 绘制功率谱对比
            ax_spectrum = axes[0, i]
            frequencies = np.arange(len(spectrum))
            
            # 正常模式
            ax_spectrum.bar(frequencies - 0.2, normal_pattern, 0.4, 
                          alpha=0.6, label='正常模式', color='blue')
            # 当前谱
            ax_spectrum.bar(frequencies + 0.2, spectrum, 0.4, 
                          alpha=0.8, label=name, color=color)
            
            ax_spectrum.set_title(f'{name}\n异常度: {anomaly_score:.3f}', fontweight='bold')
            ax_spectrum.set_xlabel('频率分量')
            ax_spectrum.set_ylabel('功率比例')
            ax_spectrum.legend()
            ax_spectrum.grid(True, alpha=0.3)
            
            # 绘制指标分解
            ax_metrics = axes[1, i]
            metrics = ['功率集中度', '模式偏差', '高频噪声', '低频缺失']
            values = [concentration, pattern_dev, high_freq_noise, low_freq_def]
            weights = [0.2, 0.3, 0.25, 0.25]
            
            bars = ax_metrics.bar(metrics, values, color=['green', 'blue', 'orange', 'red'], alpha=0.7)
            ax_metrics.set_title(f'异常度分解\n总分: {anomaly_score:.3f}', fontweight='bold')
            ax_metrics.set_ylabel('指标值')
            ax_metrics.set_ylim(0, 1)
            ax_metrics.tick_params(axis='x', rotation=45)
            ax_metrics.grid(True, alpha=0.3)
            
            # 标注权重和贡献
            for j, (bar, value, weight) in enumerate(zip(bars, values, weights)):
                contribution = value * weight
                ax_metrics.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                               f'{value:.2f}\n×{weight}\n={contribution:.3f}', 
                               ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # 打印详细计算过程
        self._print_calculation_details(results, normal_pattern)
    
    def _calc_power_concentration(self, spectrum):
        """计算功率集中度"""
        low_freq_power = np.sum(spectrum[:3])
        ideal_concentration = 0.75
        concentration = 1.0 - abs(low_freq_power - ideal_concentration) / ideal_concentration
        return max(concentration, 0.0)
    
    def _calc_pattern_deviation(self, spectrum, normal_pattern):
        """计算模式偏差（KL散度）"""
        # KL散度: KL(P||Q) = Σ P(i) * log(P(i)/Q(i))
        kl_div = np.sum(spectrum * np.log((spectrum + 1e-8) / (normal_pattern + 1e-8)))
        return min(kl_div / 3.0, 1.0)
    
    def _calc_high_frequency_noise(self, spectrum):
        """计算高频噪声"""
        if len(spectrum) < 4:
            return 0.0
        high_freq_start = len(spectrum) // 2
        high_freq_power = np.sum(spectrum[high_freq_start:])
        return min(high_freq_power / 0.1, 1.0)
    
    def _calc_low_frequency_deficiency(self, spectrum):
        """计算低频缺失"""
        fundamental_power = spectrum[0] + (spectrum[1] if len(spectrum) > 1 else 0)
        expected_fundamental = 0.5
        deficiency = max((expected_fundamental - fundamental_power) / expected_fundamental, 0.0)
        return deficiency
    
    def _print_calculation_details(self, results, normal_pattern):
        """打印详细计算过程"""
        print("\n📊 异常度计算详细过程:")
        print("=" * 60)
        
        print("\n🔢 计算公式:")
        print("异常度 = 0.3×模式偏差 + 0.25×高频噪声 + 0.25×低频缺失 + 0.2×(1-功率集中度)")
        print("\n📋 各指标含义:")
        print("1. 功率集中度: 前3项功率占比，正常应在70-85%")
        print("2. 模式偏差: 与正常模式的KL散度，越大越异常")
        print("3. 高频噪声: 后半部分频率的功率，遮挡会增加")
        print("4. 低频缺失: DC+1次谐波功率不足，主要形状丢失")
        
        for case_key, result in results.items():
            case_name = {'normal': '正常情况', 'mild_occlusion': '轻微遮挡', 'severe_occlusion': '严重遮挡'}[case_key]
            print(f"\n🔍 {case_name}:")
            print(f"   功率集中度: {result['concentration']:.3f} (权重0.2)")
            print(f"   模式偏差:   {result['pattern_deviation']:.3f} (权重0.3)")
            print(f"   高频噪声:   {result['high_freq_noise']:.3f} (权重0.25)")
            print(f"   低频缺失:   {result['low_freq_deficiency']:.3f} (权重0.25)")
            print(f"   → 最终异常度: {result['anomaly_score']:.3f}")
            
            if result['anomaly_score'] > 0.3:
                print(f"   ✅ 判定: 需要形状补全")
            else:
                print(f"   ❌ 判定: 保持不变")
    
    def _compute_fourier_coefficients(self, points, num_terms=6):
        """计算傅里叶系数"""
        if len(points) < 3:
            return np.zeros(num_terms * 2)
        
        # 中心化
        center = np.mean(points, axis=0)
        centered_points = points - center
        
        # 转换为复数
        complex_points = centered_points[:, 0] + 1j * centered_points[:, 1]
        
        # 计算傅里叶系数
        N = len(complex_points)
        t = np.linspace(0, 2 * np.pi, N, endpoint=False)
        
        coeffs = np.zeros(num_terms * 2)
        
        for k in range(num_terms):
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
    
    def _compute_power_spectrum(self, fourier_coeffs):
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
        
        return power_spectrum
    
    def _explain_frequency_generation(self):
        """解释频域成分生成机制"""
        print("\n🎓 频域成分生成机制解释:")
        print("=" * 60)
        
        explanations = [
            "🔹 DC分量 (k=0): 形状的质心位置，所有形状都有",
            "🔹 1次谐波 (k=1): 主要形状特征（椭圆、圆形的基本形状）",
            "🔹 2次谐波 (k=2): 形状的对称性和细长比",
            "🔹 3次谐波 (k=3): 三角形特征、尖角等",
            "🔹 高次谐波 (k>3): 细节、噪声、边缘不规则性"
        ]
        
        for exp in explanations:
            print(exp)
        
        print("\n🔍 为什么被遮挡物体会产生高频成分？")
        print("1. 完整形状: 边缘连续光滑 → 低频主导")
        print("2. 遮挡形状: 边缘突然中断 → 产生高频成分")
        print("3. 破碎边缘: 随机缺失点 → 全频带噪声")
        
        print("\n📐 数学原理:")
        print("傅里叶变换将空间域的不连续性转换为频域的高频成分")
        print("• 边缘越光滑 → 高频成分越少")
        print("• 边缘越破碎 → 高频成分越多")
        print("• 突变/跳跃 → 产生宽频带谱")
    
    def run_complete_demo(self):
        """运行完整演示"""
        print("🚀 功率谱异常度计算原理完整演示")
        print("=" * 60)
        
        # 演示1: 频域成分生成
        self.demonstrate_frequency_generation()
        
        # 演示2: 异常度计算
        self.demonstrate_anomaly_calculation()
        
        print("\n✅ 演示完成！")
        print("\n🎯 核心要点总结:")
        print("1. 边缘的连续性决定频域分布")
        print("2. 遮挡破坏连续性，产生高频成分") 
        print("3. 异常度通过4个指标综合计算")
        print("4. 阈值>0.3判定为遮挡，需要补全")


def main():
    """主函数"""
    print("🔬 功率谱异常度计算原理深度解析")
    print("回答两个核心问题：")
    print("1. 功率谱异常度是怎么计算的？")
    print("2. 一个边缘图是怎么同时拥有高中低的频域的？")
    print("=" * 60)
    
    demo = PowerSpectrumTheoryDemo()
    demo.run_complete_demo()


if __name__ == "__main__":
    main()
