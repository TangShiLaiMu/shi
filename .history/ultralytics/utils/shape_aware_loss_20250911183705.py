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
        self.sobel_ksize = 3  # Sobel核大小
        self.edge_threshold = 50  # 边缘阈值
        self.fourier_terms = 16  # 傅里叶级数项数
        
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
        
        # 2. Sobel边缘提取 + 傅里叶级数曲线特征融合
        edge_fourier_loss = torch.tensor(0.0, device=device)
        
        if 'img' in batch:  # 如果批次中有图像数据
            try:
                # 提取Sobel边缘并转换为傅里叶级数曲线
                edge_fourier_loss = self._compute_edge_fourier_loss(batch, preds)
                
                # 添加到总损失
                total_loss = total_loss + self.ft_coef_weight * edge_fourier_loss
                
            except Exception as e:
                print(f"警告: 边缘-傅里叶损失计算失败: {e}")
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
    
    def _compute_edge_fourier_loss(self, batch, preds):
        """
        计算基于Sobel边缘提取的傅里叶级数曲线损失
        
        Args:
            batch: 批次数据
            preds: 模型预测
            
        Returns:
            edge_fourier_loss: 边缘-傅里叶特征损失
        """
        device = self.device
        
        try:
            # 获取输入图像
            images = batch['img'].to(device)  # [B, C, H, W]
            
            # 获取真实边界框
            if 'bboxes' in batch:
                gt_bboxes = batch['bboxes'].to(device)
            else:
                return torch.tensor(0.0, device=device)
            
            # 1. 提取Sobel边缘
            edges = self._extract_sobel_edges(images)
            
            # 2. 将边缘转换为傅里叶级数曲线
            gt_fourier_curves = self._edges_to_fourier_curves(edges, gt_bboxes)
            
            # 3. 生成预测的傅里叶特征（简化版本）
            pred_fourier_curves = self._generate_pred_fourier_features(gt_bboxes)
            
            # 4. 计算损失（使用标准MSE损失）
            if gt_fourier_curves.shape[0] > 0 and pred_fourier_curves.shape[0] > 0:
                min_size = min(gt_fourier_curves.shape[0], pred_fourier_curves.shape[0])
                loss = F.mse_loss(
                    pred_fourier_curves[:min_size], 
                    gt_fourier_curves[:min_size]
                )
            else:
                loss = torch.tensor(0.0, device=device)
            
            return loss
            
        except Exception as e:
            print(f"边缘-傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=device)
    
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
        计算傅里叶系数损失
        
        Args:
            preds: 模型预测
            batch: 批次数据
            ft_results: 傅里叶系数预测结果
            
        Returns:
            ft_loss: 傅里叶系数损失
        """
        device = self.device
        
        # 傅里叶系数损失
        ft_loss = torch.tensor(0.0, device=device)
        if 'fourier_coeffs' in batch or 'ft_coeffs' in batch:
            # 优先使用fourier_coeffs，回退到ft_coeffs
            gt_fourier = batch.get('fourier_coeffs', batch.get('ft_coeffs', None))
            if gt_fourier is not None and gt_fourier.numel() > 0:
                ft_loss = self._compute_fourier_coefficient_loss_simplified(preds, gt_fourier)
        
        return ft_loss
    
    def _approximate_fourier_from_bbox(self, bboxes):
        """
        从边界框近似生成傅里叶系数（当没有精确标注时）
        
        Args:
            bboxes: [num_targets, 4] 边界框 (x_center, y_center, width, height)
            
        Returns:
            fourier_coeffs: [num_targets, ft_length] 近似的傅里叶系数
        """
        num_targets = bboxes.shape[0]
        device = bboxes.device
        
        # 简单近似：将矩形边界框转换为傅里叶系数
        # 这只是一个占位实现，实际应用中应该有更精确的转换
        fourier_coeffs = torch.zeros(num_targets, self.ft_length, device=device)
        
        # a0, c0 (中心点)
        fourier_coeffs[:, 0] = bboxes[:, 0]  # x_center
        fourier_coeffs[:, 1] = bboxes[:, 1]  # y_center
        
        # 简单的矩形近似：使用前几个傅里叶系数来近似矩形
        for i in range(min(4, self.ft_coef)):
            # 使用宽高信息填充前几个系数
            if i < 2:
                fourier_coeffs[:, 2 + 4*i] = bboxes[:, 2] * 0.5  # width contribution
                fourier_coeffs[:, 4 + 4*i] = bboxes[:, 3] * 0.5  # height contribution
        
        return fourier_coeffs
    
    def _compute_fourier_coefficient_loss_simplified(self, preds, gt_fourier):
        """
        简化的傅里叶系数损失计算（适配YOLOv8）
        
        Args:
            preds: 模型预测
            gt_fourier: 真实傅里叶系数
            
        Returns:
            ft_loss: 傅里叶系数损失
        """
        try:
            # 简化实现：使用L2损失
            if gt_fourier.numel() == 0:
                return torch.tensor(0.0, device=self.device)
                
            # 这里可以根据实际需要实现更复杂的匹配逻辑
            # 目前使用简单的L2损失作为占位
            dummy_pred = torch.zeros_like(gt_fourier, device=self.device)
            ft_loss = F.mse_loss(dummy_pred, gt_fourier)
            
            return ft_loss
            
        except Exception as e:
            print(f"傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=self.device)
    
    
    def _compute_fourier_coefficient_loss(self, preds, gt_fourier, targets):
        """计算傅里叶系数损失"""
        if gt_fourier.numel() == 0:
            return torch.tensor(0.0, device=preds[0].device)
        
        # 提取预测的傅里叶系数
        pred_fourier_list = []
        for pred in preds:
            B, channels, H, W = pred.shape
            # 假设预测格式为 [bbox + fourier_coeffs + (cls)]
            # 傅里叶系数从第64个通道开始（16*4 bbox channels）
            ft_start = 64  # reg_max * 4
            ft_end = ft_start + self.ft_length
            
            ft_pred = pred[:, ft_start:ft_end, :, :].permute(0, 2, 3, 1).flatten(0, 2)
            pred_fourier_list.append(ft_pred)
        
        # 拼接所有预测
        all_pred_fourier = torch.cat(pred_fourier_list, dim=0)  # [total_anchors, ft_length]
        
        # 这里需要更复杂的匹配逻辑，暂时使用简单的L1损失
        # 在实际实现中，需要根据正样本匹配结果来计算损失
        if all_pred_fourier.shape[0] >= gt_fourier.shape[0]:
            # 取前N个预测与目标匹配
            selected_pred = all_pred_fourier[:gt_fourier.shape[0]]
            ft_loss = self.rotation_loss(selected_pred, gt_fourier)
        else:
            # 如果预测少于目标，使用可用的预测
            repeated_gt = gt_fourier[:all_pred_fourier.shape[0]]
            ft_loss = self.rotation_loss(all_pred_fourier, repeated_gt)
        
        return ft_loss
    
    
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
    
    def _generate_fourier_from_bbox(self, bboxes):
        """
        从边界框生成简单的傅里叶系数（用于没有GT傅里叶系数的情况）
        
        Args:
            bboxes: 边界框 [N, 4] (x1, y1, x2, y2)
        
        Returns:
            fourier_coeffs: 近似的傅里叶系数 [N, coef_dim]
        """
        device = bboxes.device
        N = bboxes.shape[0]
        
        # 假设使用2项傅里叶级数
        ft_coef = getattr(self, 'ft_coef', 2)
        coef_dim = 2 + 4 * ft_coef
        
        fourier_coeffs = torch.zeros(N, coef_dim, device=device)
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2  # 中心点
            w, h = x2 - x1, y2 - y1  # 宽高
            
            # 质心
            fourier_coeffs[i, 0] = cx
            fourier_coeffs[i, 1] = cy
            
            # 第1项：基本椭圆形状
            fourier_coeffs[i, 2] = w / 2  # a1
            fourier_coeffs[i, 3] = 0      # b1  
            fourier_coeffs[i, 4] = h / 2  # c1
            fourier_coeffs[i, 5] = 0      # d1
            
            # 高阶项保持为0（简单形状）
        
        return fourier_coeffs
    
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


