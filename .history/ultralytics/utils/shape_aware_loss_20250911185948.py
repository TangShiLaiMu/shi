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
            self.ft_length = 2 + 4 * 8  # 默认8项傅里叶系数
            self.ft_coef = 8
            
        # Sobel边缘提取参数
        self.sobel_ksize = 3  # Sobel核大小 (3x3卷积核)
        self.edge_threshold = 50  # 边缘阈值 (梯度幅值阈值)
        self.fourier_terms = 16  # 傅里叶级数项数
        
        # 边缘特征统计
        self.edge_stats = {
            'total_rois': 0,
            'valid_edge_rois': 0,
            'avg_roi_area': 0,
            'avg_edge_density': 0
        }
        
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
        使用Sobel算子提取图像边缘
        
        Args:
            images: 输入图像 [B, C, H, W]
            
        Returns:
            edges: 边缘图像 [B, 1, H, W]
        """
        device = images.device
        batch_size, channels, height, width = images.shape
        
        # 转换为灰度图（如果是彩色）
        if channels == 3:
            # RGB到灰度的权重
            gray_weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
            gray_images = torch.sum(images * gray_weights, dim=1, keepdim=True)
        else:
            gray_images = images
        
        # Sobel算子核
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        # 应用Sobel算子
        edges_x = F.conv2d(gray_images, sobel_x, padding=1)
        edges_y = F.conv2d(gray_images, sobel_y, padding=1)
        
        # 计算梯度幅值
        edges = torch.sqrt(edges_x**2 + edges_y**2)
        
        # 应用阈值
        edges = torch.where(edges > self.edge_threshold, edges, torch.zeros_like(edges))
        
        return edges
    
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
            
            # 计算ROI区域面积和边缘统计
            roi_area = (x2 - x1) * (y2 - y1)
            
            if roi_edges.numel() == 0:
                continue
            
            # 将边缘点转换为傅里叶级数
            edge_points = torch.nonzero(roi_edges > 0, as_tuple=False).float()
            
            # 统计边缘点数量和密度
            edge_count = edge_points.shape[0]
            edge_density = edge_count / roi_area.float() if roi_area > 0 else 0
            
            if edge_points.shape[0] > 0:
                # 计算傅里叶系数
                fourier_coeffs = self._compute_fourier_coefficients(edge_points)
                fourier_features[i] = fourier_coeffs
                
                # 调试信息：输出边缘特征统计
                if torch.rand(1) < 0.1:  # 10%概率输出调试信息
                    print(f"[边缘特征] ROI面积: {roi_area.item():.0f}像素, "
                          f"边缘点数: {edge_count}, 边缘密度: {edge_density:.4f}")
        
        return fourier_features
    
    def _compute_fourier_coefficients(self, points):
        """
        从边缘点计算傅里叶系数
        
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
        
        # 中心化点
        center = torch.mean(points, dim=0)
        centered_points = points - center
        
        # 转换为复数形式
        complex_points = centered_points[:, 1] + 1j * centered_points[:, 0]  # x + iy
        
        # 计算傅里叶系数
        t = torch.linspace(0, 2 * math.pi, num_points, device=device)
        
        for k in range(self.fourier_terms):
            if k == 0:
                # DC分量
                ak = torch.mean(complex_points.real)
                bk = torch.mean(complex_points.imag)
            else:
                # 傅里叶系数
                exp_term = torch.exp(-1j * k * t)
                fourier_coeff = torch.mean(complex_points * exp_term)
                ak = fourier_coeff.real
                bk = fourier_coeff.imag
            
            coeffs[2*k] = ak
            coeffs[2*k + 1] = bk
        
        return coeffs
    
    def _analyze_edge_extraction(self, edges, bboxes):
        """
        分析边缘特征提取的详细信息
        
        Args:
            edges: 边缘图像 [B, 1, H, W]
            bboxes: 边界框 [N, 4]
        
        Returns:
            edge_analysis: 边缘特征分析结果
        """
        device = edges.device
        num_boxes = bboxes.shape[0]
        image_height, image_width = edges.shape[2], edges.shape[3]
        
        analysis = {
            'image_size': (image_height, image_width),
            'total_image_area': image_height * image_width,
            'edge_threshold': self.edge_threshold,
            'sobel_kernel_size': self.sobel_ksize,
            'roi_statistics': [],
            'edge_extraction_summary': {}
        }
        
        total_roi_area = 0
        total_edge_points = 0
        valid_rois = 0
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox.int()
            
            # 边界框坐标约束
            x1 = torch.clamp(x1, 0, image_width - 1)
            x2 = torch.clamp(x2, 0, image_width - 1)
            y1 = torch.clamp(y1, 0, image_height - 1)
            y2 = torch.clamp(y2, 0, image_height - 1)
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            # ROI区域信息
            roi_width = x2 - x1
            roi_height = y2 - y1
            roi_area = roi_width * roi_height
            
            # 提取ROI区域的边缘
            roi_edges = edges[i % edges.shape[0], 0, y1:y2, x1:x2]
            edge_points = torch.nonzero(roi_edges > 0, as_tuple=False)
            edge_count = edge_points.shape[0]
            edge_density = edge_count / roi_area.float() if roi_area > 0 else 0
            
            # 记录ROI统计信息
            roi_info = {
                'roi_id': i,
                'bbox': [x1.item(), y1.item(), x2.item(), y2.item()],
                'roi_size': (roi_width.item(), roi_height.item()),
                'roi_area_pixels': roi_area.item(),
                'edge_points_count': edge_count,
                'edge_density': edge_density.item(),
                'edge_coverage_percent': (edge_count / roi_area.float() * 100).item() if roi_area > 0 else 0
            }
            
            analysis['roi_statistics'].append(roi_info)
            
            # 累计统计
            total_roi_area += roi_area.item()
            total_edge_points += edge_count
            if edge_count > 0:
                valid_rois += 1
        
        # 汇总统计
        analysis['edge_extraction_summary'] = {
            'total_rois': num_boxes,
            'valid_edge_rois': valid_rois,
            'total_roi_area': total_roi_area,
            'total_edge_points': total_edge_points,
            'avg_roi_area': total_roi_area / num_boxes if num_boxes > 0 else 0,
            'avg_edge_density': total_edge_points / total_roi_area if total_roi_area > 0 else 0,
            'roi_coverage_percent': (total_roi_area / analysis['total_image_area']) * 100,
            'edge_extraction_rate': valid_rois / num_boxes if num_boxes > 0 else 0
        }
        
        return analysis
    
    def _print_edge_analysis(self, analysis):
        """打印边缘特征分析结果"""
        summary = analysis['edge_extraction_summary']
        
        print(f"\n{'='*60}")
        print(f"边缘特征提取分析报告")
        print(f"{'='*60}")
        print(f"图像尺寸: {analysis['image_size'][1]}x{analysis['image_size'][0]} ({analysis['total_image_area']:,}像素)")
        print(f"Sobel核大小: {analysis['sobel_kernel_size']}x{analysis['sobel_kernel_size']}")
        print(f"边缘阈值: {analysis['edge_threshold']}")
        print(f"\nROI统计:")
        print(f"  总ROI数量: {summary['total_rois']}")
        print(f"  有效边缘ROI: {summary['valid_edge_rois']}")
        print(f"  ROI总面积: {summary['total_roi_area']:,}像素")
        print(f"  平均ROI面积: {summary['avg_roi_area']:.1f}像素")
        print(f"  ROI覆盖率: {summary['roi_coverage_percent']:.2f}%")
        print(f"\n边缘提取:")
        print(f"  总边缘点数: {summary['total_edge_points']:,}")
        print(f"  平均边缘密度: {summary['avg_edge_density']:.4f}")
        print(f"  边缘提取成功率: {summary['edge_extraction_rate']:.2%}")
        print(f"{'='*60}\n")
    
    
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
                
                # 分析边缘提取过程（间歇性输出）
                if torch.rand(1) < 0.05:  # 5%概率进行详细分析
                    edge_analysis = self._analyze_edge_extraction(edges, bboxes)
                    self._print_edge_analysis(edge_analysis)
                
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


