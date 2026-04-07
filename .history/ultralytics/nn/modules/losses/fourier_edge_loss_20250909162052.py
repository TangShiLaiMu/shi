"""
傅里叶边缘增强损失函数
借鉴 yolov5-ft-polyiou_simple 的损失计算，适配到 YOLOv8
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple

from ultralytics.utils.loss import BboxLoss, v8ClassificationLoss, v8DetectionLoss


class FourierEdgeLoss(nn.Module):
    """
    傅里叶边缘增强损失函数
    结合传统检测损失、傅里叶系数损失和边缘特征损失
    """
    
    def __init__(self, model, ft_coef=8, n_loop=8, ec=0.3, 
                 lambda_ft=1.0, lambda_edge=0.5, lambda_cls=1.0, lambda_iou=1.0):
        """
        初始化傅里叶边缘损失函数
        
        Args:
            model: YOLO模型
            ft_coef (int): 傅里叶系数项数
            n_loop (int): 傅里叶变换循环次数
            ec (float): 系数缩放因子
            lambda_ft (float): 傅里叶损失权重
            lambda_edge (float): 边缘损失权重
            lambda_cls (float): 分类损失权重
            lambda_iou (float): IoU损失权重
        """
        super().__init__()
        
        # 基础损失函数
        self.base_loss = v8DetectionLoss(model)
        
        # 傅里叶相关参数
        self.ft_coef = ft_coef
        self.n_loop = n_loop
        self.ec = ec
        
        # 损失权重
        self.lambda_ft = lambda_ft
        self.lambda_edge = lambda_edge
        self.lambda_cls = lambda_cls
        self.lambda_iou = lambda_iou
        
        # 傅里叶系数损失
        self.ft_loss = nn.SmoothL1Loss(reduction='mean')
        
        # 边缘特征损失
        self.edge_loss = nn.MSELoss(reduction='mean')
        
        # 设备
        self.device = next(model.parameters()).device
    
    def loop_loss(self, ft_coefs_labels, ft_coef_pi, cm=None):
        """
        计算循环傅里叶损失，借鉴 yolov5-ft-polyiou_simple 的实现
        
        Args:
            ft_coefs_labels: 标签傅里叶系数 [nt, 4*term]
            ft_coef_pi: 预测傅里叶系数 [nt, 4*term]
            cm: 系数缩放向量
            
        Returns:
            torch.Tensor: 傅里叶损失
        """
        if ft_coefs_labels.shape[0] == 0:
            return torch.tensor(0.0, device=self.device)
        
        nt = ft_coefs_labels.shape[0]
        term = ft_coefs_labels.shape[1] // 4
        
        # 分解系数：a_ft, b_ft, c_ft, d_ft
        coeffs = ft_coefs_labels.view(nt, -1, 4)
        a_ft, b_ft, c_ft, d_ft = [coef.squeeze(-1) for coef in torch.split(coeffs, 1, dim=-1)]
        
        # 初始化循环损失张量
        ft_coef_loop = torch.zeros([self.n_loop, nt, ft_coefs_labels.shape[1]], 
                                  device=self.device, dtype=ft_coefs_labels.dtype)
        
        # 循环计算不同角度的傅里叶变换
        for t in range(self.n_loop):
            angle = torch.tensor(2 * math.pi * t / self.n_loop, device=self.device)
            
            for k in range(term):
                k_angle = (k + 1) * angle
                t_cos = torch.cos(k_angle)
                t_sin = torch.sin(k_angle)
                
                # 变换系数
                ft_coef_loop[t, :, 4*k + 0] = t_cos * a_ft[:, k] + t_sin * b_ft[:, k]
                ft_coef_loop[t, :, 4*k + 1] = -t_sin * a_ft[:, k] + t_cos * b_ft[:, k]
                ft_coef_loop[t, :, 4*k + 2] = t_cos * c_ft[:, k] + t_sin * d_ft[:, k]
                ft_coef_loop[t, :, 4*k + 3] = -t_sin * c_ft[:, k] + t_cos * d_ft[:, k]
        
        # 计算损失
        loss_nt = torch.abs(ft_coef_loop - ft_coef_pi.unsqueeze(0))
        
        # 应用系数缩放
        if cm is not None:
            loss_nt = loss_nt.view(*loss_nt.shape[:-1], term, 4)
            loss_nt = loss_nt / (self.ec + cm.view(1, 1, term, 1))
            loss_nt = loss_nt.view(*loss_nt.shape[:-2], term * 4)
        
        # 计算最小损失
        loss_nt = loss_nt.mean(-1)  # [n_loop, nt]
        min_loss, _ = torch.min(loss_nt, dim=0)  # [nt]
        
        return min_loss.mean()
    
    def edge_feature_loss(self, pred_features, target_features):
        """
        计算边缘特征损失
        
        Args:
            pred_features: 预测的边缘特征
            target_features: 目标边缘特征
            
        Returns:
            torch.Tensor: 边缘特征损失
        """
        if pred_features is None or target_features is None:
            return torch.tensor(0.0, device=self.device)
        
        # 调整尺寸匹配
        if pred_features.shape != target_features.shape:
            target_features = F.interpolate(
                target_features, 
                size=pred_features.shape[-2:], 
                mode='bilinear', 
                align_corners=True
            )
        
        return self.edge_loss(pred_features, target_features)
    
    def forward(self, preds, batch):
        """
        前向计算总损失
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            
        Returns:
            dict: 包含各项损失的字典
        """
        # 基础检测损失
        base_loss_dict = self.base_loss(preds, batch)
        
        # 初始化总损失字典
        loss_dict = {
            'box_loss': base_loss_dict.get('box_loss', 0) * self.lambda_iou,
            'cls_loss': base_loss_dict.get('cls_loss', 0) * self.lambda_cls,
            'dfl_loss': base_loss_dict.get('dfl_loss', 0),
            'ft_loss': torch.tensor(0.0, device=self.device),
            'edge_loss': torch.tensor(0.0, device=self.device)
        }
        
        # 如果有傅里叶系数预测和标签，计算傅里叶损失
        if hasattr(batch, 'ft_coeffs') and len(batch['ft_coeffs']) > 0:
            # 提取傅里叶系数预测（假设在预测结果中）
            # 这部分需要根据实际的模型输出格式调整
            if isinstance(preds, (list, tuple)) and len(preds) > 1:
                ft_preds = preds[1]  # 假设傅里叶预测在第二个位置
                
                # 计算傅里叶损失
                for i, (ft_pred, ft_target) in enumerate(zip(ft_preds, batch['ft_coeffs'])):
                    if ft_target.numel() > 0:
                        ft_loss = self.loop_loss(ft_target, ft_pred)
                        loss_dict['ft_loss'] += ft_loss * self.lambda_ft
        
        # 如果有边缘特征，计算边缘损失
        from ultralytics.nn.modules.network.global_state import global_state
        edge_features = global_state.get_edge_features()
        if edge_features is not None and hasattr(batch, 'edge_features'):
            edge_loss = self.edge_feature_loss(edge_features, batch['edge_features'])
            loss_dict['edge_loss'] = edge_loss * self.lambda_edge
        
        # 计算总损失
        total_loss = sum(loss_dict.values())
        loss_dict['total_loss'] = total_loss
        
        return loss_dict


class FourierContourLoss(nn.Module):
    """
    傅里叶轮廓损失，专门用于轮廓重建质量评估
    """
    
    def __init__(self, num_points=100, lambda_shape=1.0):
        """
        初始化傅里叶轮廓损失
        
        Args:
            num_points (int): 轮廓采样点数
            lambda_shape (float): 形状损失权重
        """
        super().__init__()
        self.num_points = num_points
        self.lambda_shape = lambda_shape
        
        # 形状损失函数
        self.shape_loss = nn.MSELoss(reduction='mean')
    
    def fourier_to_contour(self, ft_coeffs, center):
        """
        将傅里叶系数转换为轮廓点
        
        Args:
            ft_coeffs: 傅里叶系数 [batch, 4*terms]
            center: 中心点坐标 [batch, 2]
            
        Returns:
            torch.Tensor: 轮廓点 [batch, num_points, 2]
        """
        batch_size = ft_coeffs.shape[0]
        terms = ft_coeffs.shape[1] // 4
        
        # 参数化角度
        t = torch.linspace(0, 2*math.pi, self.num_points, device=ft_coeffs.device)
        t = t.unsqueeze(0).expand(batch_size, -1)  # [batch, num_points]
        
        # 初始化轮廓
        contour = torch.zeros(batch_size, self.num_points, 2, device=ft_coeffs.device)
        
        # 添加中心点偏移
        contour += center.unsqueeze(1)  # [batch, 1, 2] -> [batch, num_points, 2]
        
        # 傅里叶级数重建
        for k in range(terms):
            # 提取第k项的系数
            a_k = ft_coeffs[:, 4*k]      # [batch]
            b_k = ft_coeffs[:, 4*k + 1]  # [batch]
            c_k = ft_coeffs[:, 4*k + 2]  # [batch]
            d_k = ft_coeffs[:, 4*k + 3]  # [batch]
            
            # 计算频率项
            freq = (k + 1)
            cos_term = torch.cos(freq * t)  # [batch, num_points]
            sin_term = torch.sin(freq * t)  # [batch, num_points]
            
            # 添加到轮廓
            contour[:, :, 0] += (a_k.unsqueeze(1) * cos_term + b_k.unsqueeze(1) * sin_term)
            contour[:, :, 1] += (c_k.unsqueeze(1) * cos_term + d_k.unsqueeze(1) * sin_term)
        
        return contour
    
    def forward(self, pred_coeffs, pred_centers, target_coeffs, target_centers):
        """
        计算傅里叶轮廓损失
        
        Args:
            pred_coeffs: 预测的傅里叶系数
            pred_centers: 预测的中心点
            target_coeffs: 目标傅里叶系数
            target_centers: 目标中心点
            
        Returns:
            torch.Tensor: 轮廓损失
        """
        if pred_coeffs.numel() == 0 or target_coeffs.numel() == 0:
            return torch.tensor(0.0, device=pred_coeffs.device)
        
        # 重建轮廓
        pred_contour = self.fourier_to_contour(pred_coeffs, pred_centers)
        target_contour = self.fourier_to_contour(target_coeffs, target_centers)
        
        # 计算形状损失
        shape_loss = self.shape_loss(pred_contour, target_contour)
        
        return shape_loss * self.lambda_shape


class FourierDetectionLoss(nn.Module):
    """
    完整的傅里叶检测损失函数，整合所有损失组件
    """
    
    def __init__(self, nc=80, ft_coef=8, lambda_ft=1.0, lambda_cls=1.0, lambda_iou=1.0):
        """
        初始化傅里叶检测损失
        
        Args:
            nc (int): 类别数量
            ft_coef (int): 傅里叶系数项数
            lambda_ft (float): 傅里叶损失权重
            lambda_cls (float): 分类损失权重
            lambda_iou (float): IoU损失权重
        """
        super().__init__()
        
        self.nc = nc
        self.ft_coef = ft_coef
        self.ft_length = 2 + 4 * ft_coef
        
        # 损失权重
        self.lambda_ft = lambda_ft
        self.lambda_cls = lambda_cls
        self.lambda_iou = lambda_iou
        
        # 损失函数
        self.cls_loss = nn.BCEWithLogitsLoss(reduction='mean')
        self.ft_loss = nn.SmoothL1Loss(reduction='mean')
        
        # 轮廓损失
        self.contour_loss = FourierContourLoss()
    
    def forward(self, predictions, targets):
        """
        计算总损失
        
        Args:
            predictions: 模型预测 [batch, anchors, ft_length + nc]
            targets: 目标标签
            
        Returns:
            dict: 损失字典
        """
        device = predictions.device
        
        # 分离预测
        pred_ft = predictions[..., :self.ft_length]  # 傅里叶系数 + 中心点
        pred_cls = predictions[..., self.ft_length:]  # 类别
        
        # 初始化损失
        loss_dict = {
            'ft_loss': torch.tensor(0.0, device=device),
            'cls_loss': torch.tensor(0.0, device=device),
            'contour_loss': torch.tensor(0.0, device=device)
        }
        
        # 计算分类损失
        if targets.get('cls') is not None:
            loss_dict['cls_loss'] = self.cls_loss(pred_cls, targets['cls']) * self.lambda_cls
        
        # 计算傅里叶系数损失
        if targets.get('ft_coeffs') is not None:
            loss_dict['ft_loss'] = self.ft_loss(pred_ft, targets['ft_coeffs']) * self.lambda_ft
        
        # 计算轮廓损失
        if targets.get('ft_coeffs') is not None and targets.get('centers') is not None:
            pred_centers = pred_ft[..., :2]
            pred_coeffs = pred_ft[..., 2:]
            contour_loss = self.contour_loss(
                pred_coeffs, pred_centers, 
                targets['ft_coeffs'][..., 2:], targets['centers']
            )
            loss_dict['contour_loss'] = contour_loss
        
        # 总损失
        loss_dict['total_loss'] = sum(loss_dict.values())
        
        return loss_dict
