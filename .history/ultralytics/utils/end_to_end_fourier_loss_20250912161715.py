# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
端到端可微分傅里叶检测损失函数
基于YOLOv5-FT的双头架构设计
实现标准检测 + 傅里叶系数预测的联合优化
完全可微分，无梯度断裂问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

from ultralytics.utils.loss import v8DetectionLoss


class EndToEndFourierDetectionLoss(v8DetectionLoss):
    """
    端到端可微分检测损失函数
    基于YOLOv5-FT双头架构：标准检测 + 傅里叶系数预测
    完全可微分，无梯度断裂问题
    """
    
    def __init__(self, model, tal_topk=10, ft_coef_weight=1.0, 
                 ft_xy_weight=1.0, ppe_optimization=True):
        """
        初始化端到端傅里叶检测损失
        
        Args:
            model: 双头检测模型（标准检测头 + 傅里叶头）
            tal_topk: TAL算法的topk
            ft_coef_weight: 傅里叶系数损失权重
            ft_xy_weight: 傅里叶中心点损失权重
            ppe_optimization: 是否启用PPE检测优化
        """
        super().__init__(model, tal_topk)
        
        # 傅里叶损失权重
        self.ft_coef_weight = ft_coef_weight
        self.ft_xy_weight = ft_xy_weight
        self.ppe_optimization = ppe_optimization
        
        # 从模型获取傅里叶参数
        self._init_fourier_params(model)
        
        # 初始化损失函数
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        self.fourier_coef_loss = nn.SmoothL1Loss(reduction='mean')
        
        # PPE检测配置
        if self.ppe_optimization:
            self._init_ppe_config()
    
    def _init_fourier_params(self, model):
        """从模型初始化傅里叶参数"""
        # 查找傅里叶检测头
        fourier_head = None
        if hasattr(model, 'model') and len(model.model) > 0:
            for module in model.model:
                if hasattr(module, 'ft_coef'):
                    fourier_head = module
                    break
        
        if fourier_head:
            self.ft_coef = getattr(fourier_head, 'ft_coef', 6)
            self.ft_length = getattr(fourier_head, 'ft_length', 2 + 4 * 6)
        else:
            # 默认PPE优化配置
            self.ft_coef = 6  # 不超过10，适合PPE检测
            self.ft_length = 2 + 4 * self.ft_coef  # 26维
    
    def _init_ppe_config(self):
        """初始化PPE检测专用配置"""
        # PPE类别配置
        self.ppe_classes = ['helmet', 'vest', 'gloves', 'goggles', 'boots']
        self.ppe_class_weights = {
            'helmet': 1.2,    # 头盔形状相对简单
            'vest': 1.0,      # 背心形状中等复杂
            'gloves': 1.5,    # 手套形状复杂
            'goggles': 1.3,   # 护目镜形状相对复杂
            'boots': 1.1      # 靴子形状相对简单
        }
        
        # PPE遮挡检测阈值
        self.occlusion_threshold = 0.3
    
    def __call__(self, preds, batch):
        """
        计算端到端可微分损失
        
        Args:
            preds: 双头模型预测结果
                   标准检测头: [bbox, obj, cls] (前3个)
                   傅里叶头: [ft_xy, ft_coeffs] (后面的，如果存在)
            batch: 批次数据，包含预计算的傅里叶标签
            
        Returns:
            total_loss: 总损失值
            loss_items: 损失项列表 [box, obj, cls, ft_xy, ft_coef]
        """
        device = batch['img'].device
        
        # 1. 标准检测损失（继承自v8DetectionLoss）
        detection_preds = preds[:3] if len(preds) > 3 else preds
        detection_loss, detection_items = super().__call__(detection_preds, batch)
        
        # 2. 傅里叶损失（如果有傅里叶头输出）
        fourier_xy_loss = torch.tensor(0.0, device=device)
        fourier_coef_loss = torch.tensor(0.0, device=device)
        
        if len(preds) > 3 and 'fourier_targets' in batch:
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss(
                preds[3:], batch['fourier_targets'], batch
            )
        
        # 3. 合并损失
        total_loss = (detection_loss + 
                     self.ft_xy_weight * fourier_xy_loss + 
                     self.ft_coef_weight * fourier_coef_loss)
        
        # 4. 扩展损失项
        fourier_items = torch.stack([fourier_xy_loss, fourier_coef_loss])
        loss_items = torch.cat([detection_items, fourier_items])
        
        return total_loss, loss_items
    
    def _compute_fourier_loss(self, fourier_preds, fourier_targets, batch):
        """
        计算傅里叶系数损失（完全可微分）
        
        Args:
            fourier_preds: 傅里叶头预测结果 [nl][bs, na, H, W, 2+4*ft_coef]
            fourier_targets: 预计算的傅里叶标签
            batch: 批次数据
            
        Returns:
            xy_loss: 中心点损失
            coef_loss: 傅里叶系数损失
        """
        device = fourier_preds[0].device
        xy_loss = torch.tensor(0.0, device=device)
        coef_loss = torch.tensor(0.0, device=device)
        
        # 遍历每个检测层
        for i, ft_pred in enumerate(fourier_preds):
            if ft_pred is None:
                continue
                
            # 获取匹配的目标
            if i < len(fourier_targets):
                ft_target = fourier_targets[i]
                
                # 计算中心点损失（前2维）
                xy_pred = ft_pred[..., :2]  # [bs, na, H, W, 2]
                xy_target = ft_target[..., :2]  # [bs, na, H, W, 2]
                xy_loss += self.fourier_xy_loss(xy_pred, xy_target)
                
                # 计算傅里叶系数损失（后面的维度）
                coef_pred = ft_pred[..., 2:]  # [bs, na, H, W, 4*ft_coef]
                coef_target = ft_target[..., 2:]  # [bs, na, H, W, 4*ft_coef]
                
                # 应用PPE类别权重（如果可用）
                if self.ppe_optimization and 'cls' in batch:
                    coef_loss += self._weighted_fourier_loss(coef_pred, coef_target, batch['cls'])
                else:
                    coef_loss += self.fourier_coef_loss(coef_pred, coef_target)
        
        return xy_loss, coef_loss
    
    def _weighted_fourier_loss(self, coef_pred, coef_target, class_labels):
        """
        PPE类别加权的傅里叶系数损失
        
        Args:
            coef_pred: 预测的傅里叶系数
            coef_target: 目标傅里叶系数
            class_labels: 类别标签
            
        Returns:
            weighted_loss: 加权损失
        """
        base_loss = self.fourier_coef_loss(coef_pred, coef_target)
        
        # 如果有类别标签，应用权重
        if class_labels is not None and len(self.ppe_class_weights) > 0:
            # 简化的权重应用，避免复杂的索引操作
            avg_weight = sum(self.ppe_class_weights.values()) / len(self.ppe_class_weights)
            return base_loss * avg_weight
        
        return base_loss


def create_fourier_label_converter():
    """
    创建傅里叶标签转换器（用于数据预处理）
    基于YOLOv5-FT的bbox2ft方法
    """
    
    def bbox_to_fourier_coefficients(bbox, ft_coef=6, image_size=(640, 640)):
        """
        将边界框转换为傅里叶系数标签
        
        Args:
            bbox: 边界框 [cx, cy, w, h] (归一化坐标)
            ft_coef: 傅里叶项数
            image_size: 图像尺寸
            
        Returns:
            coefficients: 傅里叶系数 [a0, c0, a1, b1, c1, d1, ...]
        """
        import numpy as np
        
        cx, cy, w, h = bbox
        
        # 生成矩形四点（归一化坐标）
        points = np.array([
            [cx - w/2, cy - h/2],  # 左上
            [cx + w/2, cy - h/2],  # 右上
            [cx + w/2, cy + h/2],  # 右下
            [cx - w/2, cy + h/2],  # 左下
        ])
        
        # 插值到更多点
        N = ft_coef * 4  # 采样点数
        t = np.linspace(0, 2*np.pi, N, endpoint=False)
        
        # 重新采样边界点
        hull_x = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, 4), 
                          np.concatenate([points[:, 0], [points[0, 0]]]))
        hull_y = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, 4), 
                          np.concatenate([points[:, 1], [points[0, 1]]]))
        
        # 计算傅里叶系数
        a0 = np.mean(hull_x)
        c0 = np.mean(hull_y)
        
        coefficients = [a0, c0]
        
        for k in range(1, ft_coef + 1):
            ak = 2.0/N * np.sum(hull_x * np.cos(k * t))
            bk = 2.0/N * np.sum(hull_x * np.sin(k * t))
            ck = 2.0/N * np.sum(hull_y * np.cos(k * t))
            dk = 2.0/N * np.sum(hull_y * np.sin(k * t))
            
            coefficients.extend([ak, bk, ck, dk])
        
        return np.array(coefficients, dtype=np.float32)
    
    def convert_yolo_to_fourier_labels(yolo_label_path, ft_coef=6):
        """
        将YOLO标签文件转换为傅里叶标签文件
        
        Args:
            yolo_label_path: YOLO标签文件路径
            ft_coef: 傅里叶项数
        """
        import os
        
        with open(yolo_label_path, 'r') as f:
            lines = f.readlines()
        
        fourier_lines = []
        for line in lines:
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    
                    # 转换为傅里叶系数
                    coeffs = bbox_to_fourier_coefficients(bbox, ft_coef)
                    
                    # 格式化输出
                    coeff_str = ' '.join(f'{c:.6f}' for c in coeffs)
                    fourier_lines.append(f'{cls_id} {coeff_str}')
        
        # 写入.ft文件
        ft_path = yolo_label_path.replace('.txt', '.ft')
        with open(ft_path, 'w') as f:
            f.write('\n'.join(fourier_lines))
        
        print(f"转换完成: {yolo_label_path} -> {ft_path}")
    
    return bbox_to_fourier_coefficients, convert_yolo_to_fourier_labels
