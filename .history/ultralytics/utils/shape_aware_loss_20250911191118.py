# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
边缘感知检测损失函数
结合边界框、傅里叶系数的多任务损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math
import numpy as np
import cv2

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.modules.fourier_shape_classifier import RotationInvariantLoss
from ultralytics.nn.modules.occlusion_robust import OcclusionRobustLoss, create_occlusion_masks
from ultralytics.nn.modules.adaptive_fourier import AdaptiveFourierLoss


class EdgeAwareDetectionLoss(v8DetectionLoss):
    """
    边缘感知检测损失函数
    结合Sobel边缘提取、傅里叶级数曲线和标准损失计算
    简化的特征融合方案，无需复杂分离逻辑
    """
    
    def __init__(self, model, tal_topk=10, ft_coef_weight=1.0, 
                 rotation_loops=8, enable_occlusion_robust=False,
                 occlusion_weight=0.0, enable_adaptive_fourier=False, adaptive_loss_weight=0.8):
        """
        初始化边缘感知检测损失
        
        Args:
            model: 检测模型
            tal_topk: TAL算法的topk
            ft_coef_weight: 傅里叶系数损失权重
            rotation_loops: 旋转不变性循环数
            enable_occlusion_robust: 是否启用遮挡鲁棒性（默认关闭，避免人工创建遮挡）
            occlusion_weight: 遮挡损失权重（默认为0，避免引入额外遮挡）
            enable_adaptive_fourier: 是否启用自适应傅里叶级数
            adaptive_loss_weight: 自适应损失权重
        """
        super().__init__(model, tal_topk)
        
        # 模型引用已由父类存储，无需重复
        
        # 边缘感知相关参数
        self.ft_coef_weight = ft_coef_weight
        self.enable_occlusion_robust = enable_occlusion_robust
        self.occlusion_weight = occlusion_weight
        self.enable_adaptive_fourier = enable_adaptive_fourier
        self.adaptive_loss_weight = adaptive_loss_weight
        
        # 旋转不变损失
        self.rotation_loss = RotationInvariantLoss(n_loop=rotation_loops, ec=0.3)
        
        # 自适应傅里叶损失
        if self.enable_adaptive_fourier:
            self.adaptive_fourier_loss = AdaptiveFourierLoss()
        
        # 遮挡鲁棒性损失
        if self.enable_occlusion_robust:
            # 获取模型的ft_coef参数
            detect_head = model.model[-1] if len(model.model) > 0 else None
            model_ft_coef = getattr(detect_head, 'ft_coef', 2) if detect_head else 2
            self.occlusion_loss = OcclusionRobustLoss(
                ft_coef=model_ft_coef,
                shape_prior_weight=0.6,
                completion_weight=0.4,
                rotation_loops=rotation_loops
            )
        
        # 检测模型的傅里叶参数
        detect_head = model.model[-1] if len(model.model) > 0 else None
        if detect_head and hasattr(detect_head, 'ft_coef'):
            self.ft_length = getattr(detect_head, 'ft_length', 2 + 4 * 8)
            self.ft_coef = getattr(detect_head, 'ft_coef', 8)
        else:
            # PPE检测优化：针对个人防护设备检测的最佳配置
            self.ft_coef = 6  # PPE设备形状复杂度适中，6项足够描述轮廓
            self.ft_length = 2 + 4 * self.ft_coef  # 26维傅里叶特征
            
        # PPE检测专用的Sobel边缘提取参数
        self.sobel_ksize = 3  # Sobel核大小 (3x3适合PPE边缘)
        self.edge_threshold = 35  # 降低阈值以捕获被遮挡的微弱边缘
        self.fourier_terms = self.ft_coef  # 与模型保持一致
        
        # PPE遮挡检测参数
        self.occlusion_threshold = 0.3  # 遮挡程度阈值
        self.ppe_classes = ['helmet', 'vest', 'gloves', 'goggles', 'boots']  # PPE类别
        
    def __call__(self, preds, batch, ft_results=None):
        """
        计算总损失（简化版本）
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            ft_results: 傅里叶系数预测结果（可选）
            
        Returns:
            loss: 总损失值
            loss_items: 各项损失的详细值 [box, cls, dfl, edge_fourier]
        """
        device = self.device
        
        # 1. 直接使用标准损失计算，无需复杂分离逻辑
        base_loss = super().__call__(preds, batch)
        
        # 基础损失: [box_loss, cls_loss, dfl_loss]
        total_loss = base_loss[0] if isinstance(base_loss, tuple) else base_loss
        base_loss_items = base_loss[1] if isinstance(base_loss, tuple) and len(base_loss) > 1 else torch.zeros(3, device=device)
        
        # 2. 统一的Sobel边缘 + 傅里叶级数曲线特征融合（简化版本）
        edge_fourier_loss = torch.tensor(0.0, device=device)
        
        if 'img' in batch:  # 如果批次中有图像数据
            try:
                # 使用统一的傅里叶损失计算，无需复杂分离逻辑
                edge_fourier_loss = self._create_unified_fourier_loss(batch, preds)
                
                # 添加到总损失
                total_loss = total_loss + self.ft_coef_weight * edge_fourier_loss
                
            except Exception as e:
                print(f"警告: 统一傅里叶损失计算失败: {e}")
                edge_fourier_loss = torch.tensor(0.0, device=device)
        
        # 组合损失项张量 [box, cls, dfl, edge_fourier]
        if len(base_loss_items) >= 3:
            loss_items = torch.cat([
                base_loss_items[:3],  # [box, cls, dfl] 
                edge_fourier_loss.unsqueeze(0)
            ])
        else:
            # 备用方案
            loss_items = torch.tensor([
                base_loss_items[0] if len(base_loss_items) > 0 else 0.0,
                base_loss_items[1] if len(base_loss_items) > 1 else 0.0, 
                base_loss_items[2] if len(base_loss_items) > 2 else 0.0,
                edge_fourier_loss.item()
            ], device=device)
        
        return total_loss, loss_items.detach()
    
    def _extract_sobel_edges(self, images):
        """
        PPE专用Sobel边缘提取，针对遮挡场景增强
        
        Args:
            images: 输入图像 [B, C, H, W]
            
        Returns:
            edges: 边缘图像 [B, 1, H, W]
        """
        device = images.device
        batch_size, channels, height, width = images.shape
        
        # 转换为灰度图（如果是彩色）
        if channels == 3:
            # PPE优化：增强橙色/黄色通道权重（常见PPE颜色）
            gray_weights = torch.tensor([0.35, 0.55, 0.10], device=device).view(1, 3, 1, 1)
            gray_images = torch.sum(images * gray_weights, dim=1, keepdim=True)
        else:
            gray_images = images
        
        # PPE增强预处理：局部直方图均衡化
        gray_images = self._enhance_for_ppe(gray_images)
        
        # Sobel算子核
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        # 应用Sobel算子
        edges_x = F.conv2d(gray_images, sobel_x, padding=1)
        edges_y = F.conv2d(gray_images, sobel_y, padding=1)
        
        # 计算梯度幅值
        edges = torch.sqrt(edges_x**2 + edges_y**2)
        
        # PPE专用：自适应阈值处理
        edges = self._adaptive_threshold_ppe(edges)
        
        return edges
    
    def _enhance_for_ppe(self, gray_images):
        """
        PPE专用图像增强，提高被遮挡部分的可见性
        
        Args:
            gray_images: 灰度图像 [B, 1, H, W]
        
        Returns:
            enhanced: 增强后的图像
        """
        # 应用CLAHE类似的局部对比度增强
        enhanced = gray_images.clone()
        
        # 使用3x3平均滤波器计算局部均值
        mean_kernel = torch.ones(1, 1, 3, 3, device=gray_images.device) / 9
        local_mean = F.conv2d(gray_images, mean_kernel, padding=1)
        
        # 计算局部标准差
        local_var = F.conv2d((gray_images - local_mean)**2, mean_kernel, padding=1)
        local_std = torch.sqrt(local_var + 1e-8)
        
        # 自适应增强：在低对比度区域增强更多
        alpha = 1.5 + 1.0 / (local_std + 0.1)  # 动态增强因子
        enhanced = local_mean + alpha * (gray_images - local_mean)
        
        # 限制值域
        enhanced = torch.clamp(enhanced, 0, 255)
        
        return enhanced
    
    def _adaptive_threshold_ppe(self, edges):
        """
        PPE专用自适应阈值处理，针对遮挡情况优化
        
        Args:
            edges: 边缘图像 [B, 1, H, W]
        
        Returns:
            thresholded_edges: 阈值处理后的边缘
        """
        # 计算图像级别的边缘强度统计
        edge_mean = torch.mean(edges, dim=(2, 3), keepdim=True)
        edge_std = torch.std(edges, dim=(2, 3), keepdim=True)
        
        # 自适应阈值：基于统计的动态阈值
        adaptive_threshold = torch.clamp(
            edge_mean + 0.5 * edge_std, 
            min=self.edge_threshold * 0.7,  # 最小阈值（比固定阈值低30%）
            max=self.edge_threshold * 1.5   # 最大阈值
        )
        
        # 应用阈值
        thresholded = torch.where(edges > adaptive_threshold, edges, torch.zeros_like(edges))
        
        return thresholded
    
    def _edges_to_fourier_curves(self, edges, bboxes):
        """
        将边缘转换为傅里叶级数组成的曲线形式
        
        Args:
            edges: 边缘图像 [B, 1, H, W]
            bboxes: 边界框 [N, 4] (x1, y1, x2, y2)
            
        Returns:
            fourier_curves: 傅里叶级数曲线特征 [N, fourier_terms * 2]
        """
        device = edges.device
        num_boxes = bboxes.shape[0]
        fourier_features = torch.zeros(num_boxes, self.fourier_terms * 2, device=device)
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox.int()
            
            # 确保边界框在图像范围内
            x1 = torch.clamp(x1, 0, edges.shape[3] - 1)
            x2 = torch.clamp(x2, 0, edges.shape[3] - 1)
            y1 = torch.clamp(y1, 0, edges.shape[2] - 1)
            y2 = torch.clamp(y2, 0, edges.shape[2] - 1)
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            # 提取边界框区域的边缘
            roi_edges = edges[i % edges.shape[0], 0, y1:y2, x1:x2]
            
            if roi_edges.numel() == 0:
                continue
            
            # 将边缘点转换为傅里叶级数
            edge_points = torch.nonzero(roi_edges > 0, as_tuple=False).float()
            
            if edge_points.shape[0] > 0:
                # 计算傅里叶系数
                fourier_coeffs = self._compute_fourier_coefficients(edge_points)
                fourier_features[i] = fourier_coeffs
        
        return fourier_features
    
    def _compute_fourier_coefficients(self, points):
        """
        PPE专用傅里叶系数计算，针对遮挡情况优化
        
        Args:
            points: 边缘点坐标 [N, 2] (y, x)
            
        Returns:
            coeffs: 傅里叶系数 [fourier_terms * 2]
        """
        device = points.device
        num_points = points.shape[0]
        coeffs = torch.zeros(self.fourier_terms * 2, device=device)
        
        if num_points < 3:
            return coeffs
        
        # PPE优化：点云预处理
        points = self._preprocess_edge_points_for_ppe(points)
        
        # 中心化点
        center = torch.mean(points, dim=0)
        centered_points = points - center
        
        # 转换为复数形式
        complex_points = centered_points[:, 1] + 1j * centered_points[:, 0]  # x + iy
        
        # PPE优化：针对遮挡的傅里叶系数计算
        coeffs = self._compute_occlusion_aware_fourier(complex_points, num_points, device)
        
        return coeffs
    
    def _preprocess_edge_points_for_ppe(self, points):
        """
        PPE边缘点预处理，过滤噪点并增强连续性
        
        Args:
            points: 原始边缘点 [N, 2]
            
        Returns:
            filtered_points: 过滤后的边缘点
        """
        if points.shape[0] < 10:
            return points
            
        # 1. 基于距离的离群点过滤
        center = torch.mean(points, dim=0)
        distances = torch.norm(points - center, dim=1)
        dist_threshold = torch.quantile(distances, 0.95)  # 95%分位数
        valid_mask = distances <= dist_threshold
        
        # 2. 保留足够的点数
        if torch.sum(valid_mask) > 5:
            points = points[valid_mask]
            
        # 3. 按角度排序以确保连续性
        center = torch.mean(points, dim=0)
        relative_points = points - center
        angles = torch.atan2(relative_points[:, 0], relative_points[:, 1])
        sorted_indices = torch.argsort(angles)
        points = points[sorted_indices]
        
        return points
    
    def _compute_occlusion_aware_fourier(self, complex_points, num_points, device):
        """
        遮挡感知的傅里叶系数计算
        
        Args:
            complex_points: 复数形式的点坐标
            num_points: 点的数量
            device: 设备
            
        Returns:
            coeffs: 傅里叶系数
        """
        coeffs = torch.zeros(self.fourier_terms * 2, device=device)
        
        # 生成参数化的时间序列
        t = torch.linspace(0, 2 * math.pi, num_points, device=device)
        
        # PPE优化：使用加权窗口函数
        window = self._create_ppe_window(num_points, device)
        weighted_points = complex_points * window
        
        for k in range(self.fourier_terms):
            if k == 0:
                # DC分量：质心位置
                ak = torch.mean(weighted_points.real)
                bk = torch.mean(weighted_points.imag)
            else:
                # 高阶傅里叶系数：形状细节
                exp_term = torch.exp(-1j * k * t)
                fourier_coeff = torch.mean(weighted_points * exp_term)
                
                # PPE专用：对低频分量增加权重（主要形状）
                if k <= 3:
                    weight = 1.0 + 0.5 * (4 - k) / 4  # 低频权重增强
                else:
                    weight = 1.0
                
                ak = fourier_coeff.real * weight
                bk = fourier_coeff.imag * weight
            
            coeffs[2*k] = ak
            coeffs[2*k + 1] = bk
        
        return coeffs
    
    def _create_ppe_window(self, num_points, device):
        """
        创建PPE专用的窗口函数，强调完整边缘部分
        
        Args:
            num_points: 点的数量
            device: 设备
            
        Returns:
            window: 窗口权重 [num_points]
        """
        # 使用汉明窗口的变体，中心权重更高
        n = torch.arange(num_points, device=device, dtype=torch.float32)
        
        # PPE优化：中心加权的窗口函数
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * n / (num_points - 1))
        
        # 进一步增强中心区域（通常是完整可见的部分）
        center_boost = 1.0 + 0.3 * torch.exp(-((n - num_points/2) / (num_points/4))**2)
        window = window * center_boost
        
        return window
    
    def _get_ppe_specific_config(self, class_id):
        """
        获取PPE类别特定的配置参数
        
        Args:
            class_id: PPE类别ID (0-4: helmet, vest, gloves, goggles, boots)
            
        Returns:
            config: 类别特定的配置字典
        """
        # PPE类别特定参数配置
        ppe_configs = {
            0: {'name': 'helmet', 'ft_coef': 4, 'edge_boost': 1.0, 'shape_complexity': 'simple'},
            1: {'name': 'vest', 'ft_coef': 6, 'edge_boost': 1.2, 'shape_complexity': 'medium'},
            2: {'name': 'gloves', 'ft_coef': 8, 'edge_boost': 1.5, 'shape_complexity': 'complex'},
            3: {'name': 'goggles', 'ft_coef': 5, 'edge_boost': 1.1, 'shape_complexity': 'medium'},
            4: {'name': 'boots', 'ft_coef': 6, 'edge_boost': 1.0, 'shape_complexity': 'medium'}
        }
        
        return ppe_configs.get(class_id, ppe_configs[1])  # 默认使用vest配置
    
    def _compute_ppe_adaptive_fourier(self, edge_points, class_id):
        """
        基于PPE类别的自适应傅里叶系数计算
        
        Args:
            edge_points: 边缘点 [N, 2]
            class_id: PPE类别ID
            
        Returns:
            adaptive_coeffs: 自适应傅里叶系数
        """
        device = edge_points.device
        config = self._get_ppe_specific_config(class_id)
        
        # 根据PPE类别调整傅里叶项数
        adaptive_terms = min(config['ft_coef'], self.fourier_terms)
        adaptive_coeffs = torch.zeros(adaptive_terms * 2, device=device)
        
        if edge_points.shape[0] < 3:
            return adaptive_coeffs
        
        # PPE类别特定的预处理
        if config['shape_complexity'] == 'complex':
            # 复杂形状：更精细的点处理
            edge_points = self._refine_complex_ppe_points(edge_points)
        elif config['shape_complexity'] == 'simple':
            # 简单形状：简化处理
            edge_points = self._simplify_simple_ppe_points(edge_points)
        
        # 计算自适应傅里叶系数
        center = torch.mean(edge_points, dim=0)
        centered_points = edge_points - center
        complex_points = centered_points[:, 1] + 1j * centered_points[:, 0]
        
        t = torch.linspace(0, 2 * math.pi, edge_points.shape[0], device=device)
        
        for k in range(adaptive_terms):
            if k == 0:
                ak = torch.mean(complex_points.real)
                bk = torch.mean(complex_points.imag)
            else:
                exp_term = torch.exp(-1j * k * t)
                fourier_coeff = torch.mean(complex_points * exp_term)
                
                # 类别特定的权重调整
                weight = config['edge_boost'] * (1.0 + 0.3 * (adaptive_terms - k) / adaptive_terms)
                ak = fourier_coeff.real * weight
                bk = fourier_coeff.imag * weight
            
            adaptive_coeffs[2*k] = ak
            adaptive_coeffs[2*k + 1] = bk
        
        return adaptive_coeffs
    
    def _refine_complex_ppe_points(self, points):
        """复杂PPE形状的点精化处理（如手套）"""
        if points.shape[0] < 20:
            return points
        
        # 使用更精细的角度采样
        center = torch.mean(points, dim=0)
        relative_points = points - center
        angles = torch.atan2(relative_points[:, 0], relative_points[:, 1])
        
        # 密集采样保留更多细节
        sorted_indices = torch.argsort(angles)
        return points[sorted_indices]
    
    def _simplify_simple_ppe_points(self, points):
        """简单PPE形状的点简化处理（如安全帽）"""
        if points.shape[0] < 8:
            return points
        
        # 使用更稀疏的采样
        center = torch.mean(points, dim=0)
        relative_points = points - center
        distances = torch.norm(relative_points, dim=1)
        
        # 保留主要轮廓点
        dist_threshold = torch.quantile(distances, 0.8)
        major_points = points[distances >= dist_threshold * 0.6]
        
        return major_points if major_points.shape[0] >= 6 else points
    
    
    def _generate_pred_fourier_features(self, bboxes):
        """
        从边界框生成预测的傅里叶特征（简化实现）
        
        Args:
            bboxes: 边界框 [N, 4]
            
        Returns:
            pred_features: 预测的傅里叶特征 [N, fourier_terms * 2]
        """
        device = bboxes.device
        num_boxes = bboxes.shape[0]
        pred_features = torch.zeros(num_boxes, self.fourier_terms * 2, device=device)
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            
            # 基于边界框几何特征生成傅里叶系数
            pred_features[i, 0] = cx  # DC分量 x
            pred_features[i, 1] = cy  # DC分量 y
            
            # 基本形状特征
            for k in range(1, min(4, self.fourier_terms)):
                pred_features[i, 2*k] = w / (2**k) * math.cos(k * math.pi / 4)
                pred_features[i, 2*k + 1] = h / (2**k) * math.sin(k * math.pi / 4)
        
        return pred_features
    
    def _compute_fourier_losses(self, preds, batch, ft_results):
        """
        计算傅里叶系数损失（简化版本）
        
        Args:
            preds: 模型预测
            batch: 批次数据
            ft_results: 傅里叶系数预测结果
            
        Returns:
            ft_loss: 傅里叶系数损失
        """
        device = self.device
        
        # 简化实现：直接使用边缘-傅里叶损失
        try:
            if 'img' in batch:
                return self._compute_edge_fourier_loss(batch, preds)
            else:
                return torch.tensor(0.0, device=device)
        except Exception as e:
            print(f"傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=device)
    
    def _compute_integrated_features(self, edge_fourier_features, bbox_features):
        """
        整合边缘-傅里叶特征和边界框特征
        
        Args:
            edge_fourier_features: 边缘-傅里叶特征 [N, fourier_terms * 2]
            bbox_features: 边界框特征 [N, 4]
            
        Returns:
            integrated_features: 整合后的特征 [N, fourier_terms * 2]
        """
        device = edge_fourier_features.device
        
        # 简单的特征融合：加权平均
        alpha = 0.7  # 边缘特征权重
        beta = 0.3   # 边界框特征权重
        
        # 将边界框特征扩展到傅里叶特征维度
        expanded_bbox_features = torch.zeros_like(edge_fourier_features, device=device)
        if bbox_features.shape[1] >= 4:
            # 使用边界框中心作为DC分量
            expanded_bbox_features[:, 0] = (bbox_features[:, 0] + bbox_features[:, 2]) / 2  # cx
            expanded_bbox_features[:, 1] = (bbox_features[:, 1] + bbox_features[:, 3]) / 2  # cy
            
            # 使用尺寸信息填充其他系数
            w = bbox_features[:, 2] - bbox_features[:, 0]
            h = bbox_features[:, 3] - bbox_features[:, 1]
            for i in range(1, min(8, edge_fourier_features.shape[1] // 2)):
                expanded_bbox_features[:, 2*i] = w / (2**i)
                expanded_bbox_features[:, 2*i + 1] = h / (2**i)
        
        # 特征融合
        integrated_features = alpha * edge_fourier_features + beta * expanded_bbox_features
        
        return integrated_features
    
    def _compute_standard_fourier_loss(self, pred_features, gt_features):
        """
        计算标准傅里叶特征损失（简化版本）
        
        Args:
            pred_features: 预测特征 [N, feature_dim]
            gt_features: 真实特征 [N, feature_dim]
            
        Returns:
            loss: 标准损失值
        """
        try:
            if pred_features.numel() == 0 or gt_features.numel() == 0:
                return torch.tensor(0.0, device=self.device)
                
            # 使用标准MSE损失，无需复杂的匹配逻辑
            if pred_features.shape != gt_features.shape:
                min_size = min(pred_features.shape[0], gt_features.shape[0])
                pred_features = pred_features[:min_size]
                gt_features = gt_features[:min_size]
            
            loss = F.mse_loss(pred_features, gt_features)
            return loss
            
        except Exception as e:
            print(f"标准傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=self.device)
    
    def _extract_bbox_features_from_preds(self, preds):
        """
        从模型预测中提取边界框特征（简化版本）
        
        Args:
            preds: 模型预测结果
            
        Returns:
            bbox_features: 边界框特征 [N, 4]
        """
        # 简化实现：返回空特征，实际应用中需要根据实际模型结构进行调整
        device = preds[0].device if preds else self.device
        return torch.zeros(1, 4, device=device)
    
    
    def _compute_occlusion_robust_loss(self, preds, batch, ft_results):
        """
        计算遮挡鲁棒性损失（已简化）
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            ft_results: 傅里叶系数预测结果
        
        Returns:
            occlusion_loss: 遮挡鲁棒性损失
        """
        device = self.device
        
        # 简化实现：只在有真实遮挡掩码时计算损失
        try:
                occlusion_mask = batch.get('occlusion_mask', None)
                if occlusion_mask is None:
                    return torch.tensor(0.0, device=device)
                
            # 使用边缘-傅里叶损失的简化版本
            if 'img' in batch:
                base_loss = self._compute_edge_fourier_loss(batch, preds)
                # 在有遮挡的情况下增加损失权重
                occlusion_weight = torch.mean(occlusion_mask.float())
                return base_loss * occlusion_weight
            else:
                return torch.tensor(0.0, device=device)
                
        except Exception as e:
            print(f"警告: 遮挡鲁棒性损失计算失败: {e}")
            return torch.tensor(0.0, device=device)
    
    def _create_unified_fourier_loss(self, batch, preds):
        """
        创建统一的傅里叶损失（无需复杂分离）
        
        Args:
            batch: 批次数据
            preds: 模型预测
        
        Returns:
            unified_loss: 统一的傅里叶损失
        """
        device = self.device
        
        try:
            # 1. 提取边缘-傅里叶特征
            if 'img' in batch and 'bboxes' in batch:
                images = batch['img'].to(device)
                bboxes = batch['bboxes'].to(device)
                
                # 提取Sobel边缘
                edges = self._extract_sobel_edges(images)
                
                # 转换为傅里叶特征
                edge_fourier_features = self._edges_to_fourier_curves(edges, bboxes)
                
                # 2. 提取边界框特征
                bbox_features = self._extract_bbox_features_from_preds(preds)
                
                # 3. 特征融合
                if edge_fourier_features.shape[0] > 0:
                    integrated_features = self._compute_integrated_features(
                        edge_fourier_features, 
                        bbox_features[:edge_fourier_features.shape[0]] if bbox_features.shape[0] > 0 else edge_fourier_features
                    )
                    
                    # 4. 计算标准损失
                    # 生成目标特征（简化版本）
                    target_features = self._generate_pred_fourier_features(bboxes)
                    
                    unified_loss = self._compute_standard_fourier_loss(integrated_features, target_features)
                    return unified_loss
                else:
                    return torch.tensor(0.0, device=device)
            else:
                return torch.tensor(0.0, device=device)
                
        except Exception as e:
            print(f"统一傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=device)
    
    def _compute_adaptive_fourier_loss(self, preds, batch, ft_results):
        """
        计算自适应傅里叶损失（已简化，保留接口兼容性）
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            ft_results: 傅里叶系数预测结果
        
        Returns:
            adaptive_loss: 自适应傅里叶损失
        """
        device = self.device
        
        # 简化实现：使用边缘-傅里叶损失代替
        try:
            if 'img' in batch:
                return self._compute_edge_fourier_loss(batch, preds) * 0.5
            else:
                return torch.tensor(0.0, device=device)
        except Exception as e:
            print(f"警告: 自适应傅里叶损失计算失败: {e}")
            return torch.tensor(0.0, device=device)


