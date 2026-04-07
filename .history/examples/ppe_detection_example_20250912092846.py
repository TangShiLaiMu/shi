#!/usr/bin/env python3
"""
PPE Detection Example with Occlusion Handling
基于yolov5-ft-polyiou_simple思想的PPE检测示例

优化特性：
1. 傅里叶级数项数控制在10以内
2. 针对遮挡场景的边缘增强
3. PPE类别特定的形状建模
4. 实时性能优化

作者: Ultralytics Team
日期: 2024
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import yaml

from ultralytics import YOLO
from ultralytics.utils.shape_aware_loss import EdgeAwareDetectionLoss
from ultralytics.utils.plotting import Annotator, colors


class PPEDetector:
    """
    PPE检测器 - 专门处理个人防护设备检测和遮挡问题
    """
    
    def __init__(self, model_path=None, config_path=None):
        """
        初始化PPE检测器
        
        Args:
            model_path: 模型权重路径
            config_path: 配置文件路径
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载配置
        if config_path:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._get_default_config()
        
        # 初始化模型
        if model_path:
            self.model = YOLO(model_path)
        else:
            # 使用默认的YOLOv8模型
            self.model = YOLO('yolov8s.pt')
        
        # 设置PPE类别
        self.ppe_classes = self.config.get('names', ['helmet', 'vest', 'gloves', 'goggles', 'boots'])
        self.ft_coef = self.config.get('ft_coef', 6)
        
        print(f"🔧 PPE检测器初始化完成")
        print(f"📊 傅里叶级数项数: {self.ft_coef}")
        print(f"🎯 PPE类别: {self.ppe_classes}")
        print(f"💻 设备: {self.device}")
    
    def _get_default_config(self):
        """获取默认配置"""
        return {
            'ft_coef': 6,
            'names': ['helmet', 'vest', 'gloves', 'goggles', 'boots'],
            'edge_threshold': 35,
            'conf_thres': 0.25,
            'iou_thres': 0.45,
            'max_det': 300
        }
    
    def detect_ppe(self, image_path, save_path=None, show_edges=False):
        """
        检测图像中的PPE设备
        
        Args:
            image_path: 输入图像路径
            save_path: 保存路径
            show_edges: 是否显示边缘检测结果
            
        Returns:
            results: 检测结果
        """
        # 读取图像
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 运行检测
        results = self.model(img, 
                           conf=self.config['conf_thres'],
                           iou=self.config['iou_thres'],
                           max_det=self.config['max_det'])
        
        # 处理结果
        annotated_img = self._annotate_results(img.copy(), results[0])
        
        # 如果需要显示边缘
        if show_edges:
            edge_img = self._extract_and_show_edges(img)
            # 将边缘图和检测结果并排显示
            annotated_img = self._combine_images(annotated_img, edge_img)
        
        # 保存结果
        if save_path:
            cv2.imwrite(str(save_path), annotated_img)
            print(f"💾 结果已保存到: {save_path}")
        
        return results, annotated_img
    
    def _annotate_results(self, img, result):
        """标注检测结果"""
        annotator = Annotator(img, line_width=2)
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confs, classes):
                # 获取类别特定配置
                config = self._get_ppe_config(cls)
                
                # 绘制边界框
                label = f"{self.ppe_classes[cls]} {conf:.2f}"
                color = colors(cls, True)
                
                # 根据遮挡程度调整显示
                occlusion_level = self._estimate_occlusion(box, img)
                if occlusion_level > 0.3:
                    label += f" (遮挡:{occlusion_level:.1%})"
                    # 使用虚线框表示被遮挡的物体
                    annotator.box_label(box, label, color=color, line_style='dashed')
                else:
                    annotator.box_label(box, label, color=color)
        
        return annotator.result()
    
    def _get_ppe_config(self, class_id):
        """获取PPE类别配置"""
        configs = {
            0: {'name': 'helmet', 'ft_coef': 4, 'complexity': 'simple'},
            1: {'name': 'vest', 'ft_coef': 6, 'complexity': 'medium'},
            2: {'name': 'gloves', 'ft_coef': 8, 'complexity': 'complex'},
            3: {'name': 'goggles', 'ft_coef': 5, 'complexity': 'medium'},
            4: {'name': 'boots', 'ft_coef': 6, 'complexity': 'medium'}
        }
        return configs.get(class_id, configs[1])
    
    def _estimate_occlusion(self, box, img):
        """
        基于功率谱的高级遮挡估计
        
        Args:
            box: 边界框 [x1, y1, x2, y2]
            img: 原始图像
            
        Returns:
            occlusion_level: 遮挡程度 [0, 1]
        """
        x1, y1, x2, y2 = map(int, box)
        roi = img[y1:y2, x1:x2]
        
        if roi.size == 0:
            return 0.0
        
        # 1. 提取ROI边缘
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 30, 80)  # 使用较低阈值
        
        # 2. 获取边缘点
        edge_points = np.column_stack(np.where(edges > 0))
        
        if len(edge_points) < 10:
            return 0.8  # 边缘点太少，可能严重遮挡
        
        # 3. 计算简化的傅里叶系数
        fourier_coeffs = self._compute_simple_fourier_coefficients(edge_points)
        
        # 4. 计算功率谱
        power_spectrum = self._compute_simple_power_spectrum(fourier_coeffs)
        
        # 5. 分析功率谱特征
        occlusion_level = self._analyze_power_spectrum_for_occlusion(power_spectrum)
        
        return occlusion_level
    
    def _compute_simple_fourier_coefficients(self, edge_points, num_terms=6):
        """计算简化的傅里叶系数"""
        if len(edge_points) < 3:
            return np.zeros(num_terms * 2)
        
        # 中心化
        center = np.mean(edge_points, axis=0)
        centered_points = edge_points - center
        
        # 转换为复数
        complex_points = centered_points[:, 1] + 1j * centered_points[:, 0]
        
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
    
    def _compute_simple_power_spectrum(self, fourier_coeffs):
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
    
    def _analyze_power_spectrum_for_occlusion(self, power_spectrum):
        """分析功率谱判断遮挡程度"""
        if len(power_spectrum) < 3:
            return 0.0
        
        # 1. 低频功率集中度检查
        low_freq_power = np.sum(power_spectrum[:3])
        ideal_concentration = 0.75
        concentration_deviation = abs(low_freq_power - ideal_concentration) / ideal_concentration
        
        # 2. 高频噪声检查
        if len(power_spectrum) > 3:
            high_freq_power = np.sum(power_spectrum[3:])
            noise_level = min(high_freq_power / 0.1, 1.0)
        else:
            noise_level = 0.0
        
        # 3. 基础成分缺失检查
        fundamental_power = power_spectrum[0] + (power_spectrum[1] if len(power_spectrum) > 1 else 0)
        deficiency = max((0.5 - fundamental_power) / 0.5, 0.0)
        
        # 综合评估
        occlusion_score = (
            0.4 * concentration_deviation +
            0.3 * noise_level +
            0.3 * deficiency
        )
        
        return min(occlusion_score, 1.0)
    
    def _extract_and_show_edges(self, img):
        """提取并显示边缘"""
        # 转为灰度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # PPE优化的边缘检测
        # 使用更低的阈值检测微弱边缘
        edges = cv2.Canny(gray, 20, 60)
        
        # 形态学处理增强连通性
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 转为彩色以便显示
        edge_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        return edge_img
    
    def _combine_images(self, img1, img2):
        """组合两个图像"""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # 调整到相同高度
        if h1 != h2:
            img2 = cv2.resize(img2, (int(w2 * h1 / h2), h1))
        
        return np.hstack([img1, img2])
    
    def batch_detect(self, input_dir, output_dir=None):
        """
        批量检测
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
        """
        input_path = Path(input_dir)
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        # 支持的图像格式
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        
        image_files = [f for f in input_path.iterdir() 
                      if f.suffix.lower() in image_exts]
        
        print(f"🔍 发现 {len(image_files)} 个图像文件")
        
        results_summary = {
            'total_images': len(image_files),
            'total_detections': 0,
            'ppe_counts': {cls: 0 for cls in self.ppe_classes}
        }
        
        for i, img_file in enumerate(image_files):
            print(f"📷 处理 ({i+1}/{len(image_files)}): {img_file.name}")
            
            try:
                # 检测
                results, annotated_img = self.detect_ppe(
                    img_file, 
                    output_path / f"detected_{img_file.name}" if output_dir else None,
                    show_edges=True
                )
                
                # 统计结果
                if results[0].boxes is not None:
                    detections = len(results[0].boxes)
                    results_summary['total_detections'] += detections
                    
                    # 统计各类别
                    classes = results[0].boxes.cls.cpu().numpy().astype(int)
                    for cls in classes:
                        if cls < len(self.ppe_classes):
                            results_summary['ppe_counts'][self.ppe_classes[cls]] += 1
                
            except Exception as e:
                print(f"❌ 处理失败 {img_file.name}: {e}")
        
        # 打印统计结果
        print(f"\n📊 检测统计:")
        print(f"总图像数: {results_summary['total_images']}")
        print(f"总检测数: {results_summary['total_detections']}")
        print(f"PPE类别统计:")
        for cls, count in results_summary['ppe_counts'].items():
            print(f"  {cls}: {count}")
        
        return results_summary


def main():
    """主函数 - 示例用法"""
    
    # 使用配置文件初始化
    config_path = "ultralytics/cfg/ppe_detection.yaml"
    detector = PPEDetector(config_path=config_path)
    
    print("🚀 PPE检测示例")
    print(f"基于yolov5-ft-polyiou_simple的优化方案")
    print(f"傅里叶级数项数限制: ≤10 (当前使用: {detector.ft_coef})")
    print("=" * 50)
    
    # 单张图像检测示例
    try:
        # 替换为您的图像路径
        image_path = "path/to/your/ppe_image.jpg"
        output_path = "output/detected_result.jpg"
        
        results, annotated_img = detector.detect_ppe(
            image_path, 
            output_path, 
            show_edges=True
        )
        
        print("✅ 单张图像检测完成")
        
    except Exception as e:
        print(f"⚠️  单张图像检测失败: {e}")
    
    # 批量检测示例
    try:
        input_dir = "data/ppe_images"
        output_dir = "output/batch_results"
        
        summary = detector.batch_detect(input_dir, output_dir)
        print("✅ 批量检测完成")
        
    except Exception as e:
        print(f"⚠️  批量检测失败: {e}")


if __name__ == "__main__":
    main()
