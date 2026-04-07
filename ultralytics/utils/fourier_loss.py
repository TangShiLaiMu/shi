# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶检测损失函数模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional
from ultralytics.utils.fourier import (
    generate_fourier_curve_from_coeffs,
    fourier_coeffs_to_bbox,
    is_point_inside_fourier_curve
)


class FourierDetectionLoss(nn.Module):
    """
    傅里叶检测损失函数
    
    结合了分类损失、傅里叶系数回归损失和IoU损失
    """
    
    def __init__(self, nc: int = 80, ft_coef: int = 8, lambda_ft: float = 1.0, 
                 lambda_cls: float = 1.0, lambda_iou: float = 1.0):
        """
        初始化傅里叶检测损失函数
        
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
        self.ft_length = 2 + 4 * ft_coef  # 中心点 + 傅里叶系数
        self.lambda_ft = lambda_ft
        self.lambda_cls = lambda_cls
        self.lambda_iou = lambda_iou
        
        # 分类损失
        self.cls_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        # 傅里叶系数回归损失
        self.ft_loss = nn.MSELoss(reduction='none')
        
        # IoU损失
        self.iou_loss = IoULoss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        计算损失
        
        Args:
            predictions (torch.Tensor): 模型预测 [batch, num_detections, ft_length + nc]
            targets (torch.Tensor): 真实标签 [batch, num_targets, ft_length + nc]
            
        Returns:
            Tuple[torch.Tensor, dict]: (总损失, 损失字典)
        """
        batch_size = predictions.shape[0]
        
        # 分离傅里叶系数和类别预测
        ft_pred = predictions[..., :self.ft_length]
        cls_pred = predictions[..., self.ft_length:]
        
        # 分离傅里叶系数和类别标签
        ft_target = targets[..., :self.ft_length]
        cls_target = targets[..., self.ft_length:]
        
        # 计算各种损失
        ft_loss = self._compute_fourier_loss(ft_pred, ft_target)
        cls_loss = self._compute_classification_loss(cls_pred, cls_target)
        iou_loss = self._compute_iou_loss(ft_pred, ft_target)
        
        # 总损失
        total_loss = (self.lambda_ft * ft_loss + 
                     self.lambda_cls * cls_loss + 
                     self.lambda_iou * iou_loss)
        
        # 损失字典
        loss_dict = {
            'total_loss': total_loss,
            'fourier_loss': ft_loss,
            'classification_loss': cls_loss,
            'iou_loss': iou_loss
        }
        
        return total_loss, loss_dict
    
    def _compute_fourier_loss(self, ft_pred: torch.Tensor, ft_target: torch.Tensor) -> torch.Tensor:
        """
        计算傅里叶系数损失
        
        Args:
            ft_pred (torch.Tensor): 预测的傅里叶系数
            ft_target (torch.Tensor): 真实的傅里叶系数
            
        Returns:
            torch.Tensor: 傅里叶损失
        """
        # 中心点坐标损失
        center_loss = self.ft_loss(ft_pred[..., :2], ft_target[..., :2]).mean()
        
        # 傅里叶系数损失
        coeff_loss = self.ft_loss(ft_pred[..., 2:], ft_target[..., 2:]).mean()
        
        return center_loss + coeff_loss
    
    def _compute_classification_loss(self, cls_pred: torch.Tensor, cls_target: torch.Tensor) -> torch.Tensor:
        """
        计算分类损失
        
        Args:
            cls_pred (torch.Tensor): 预测的类别概率
            cls_target (torch.Tensor): 真实的类别标签
            
        Returns:
            torch.Tensor: 分类损失
        """
        # 使用BCE损失
        cls_loss = self.cls_loss(cls_pred, cls_target)
        
        # 只计算有目标的损失
        valid_mask = (cls_target.sum(dim=-1) > 0).float()
        cls_loss = (cls_loss * valid_mask.unsqueeze(-1)).mean()
        
        return cls_loss
    
    def _compute_iou_loss(self, ft_pred: torch.Tensor, ft_target: torch.Tensor) -> torch.Tensor:
        """
        计算IoU损失
        
        Args:
            ft_pred (torch.Tensor): 预测的傅里叶系数
            ft_target (torch.Tensor): 真实的傅里叶系数
            
        Returns:
            torch.Tensor: IoU损失
        """
        batch_size = ft_pred.shape[0]
        total_iou_loss = 0
        
        for b in range(batch_size):
            pred_boxes = self._fourier_to_boxes(ft_pred[b])
            target_boxes = self._fourier_to_boxes(ft_target[b])
            
            if len(pred_boxes) > 0 and len(target_boxes) > 0:
                iou_loss = self.iou_loss(pred_boxes, target_boxes)
                total_iou_loss += iou_loss
        
        return total_iou_loss / max(batch_size, 1)
    
    def _fourier_to_boxes(self, ft_coeffs: torch.Tensor) -> torch.Tensor:
        """
        将傅里叶系数转换为边界框
        
        Args:
            ft_coeffs (torch.Tensor): 傅里叶系数
            
        Returns:
            torch.Tensor: 边界框 [x1, y1, x2, y2]
        """
        boxes = []
        
        for i in range(ft_coeffs.shape[0]):
            coeff = ft_coeffs[i].detach().cpu().numpy()
            try:
                x_min, y_min, x_max, y_max = fourier_coeffs_to_bbox(coeff)
                boxes.append([x_min, y_min, x_max, y_max])
            except:
                continue
        
        if len(boxes) > 0:
            return torch.tensor(boxes, device=ft_coeffs.device)
        else:
            return torch.empty(0, 4, device=ft_coeffs.device)


class IoULoss(nn.Module):
    """
    IoU损失函数
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        计算IoU损失
        
        Args:
            pred_boxes (torch.Tensor): 预测的边界框 [N, 4]
            target_boxes (torch.Tensor): 真实的边界框 [M, 4]
            
        Returns:
            torch.Tensor: IoU损失
        """
        if len(pred_boxes) == 0 or len(target_boxes) == 0:
            return torch.tensor(0.0, device=pred_boxes.device)
        
        # 计算IoU矩阵
        iou_matrix = self._compute_iou_matrix(pred_boxes, target_boxes)
        
        # 计算损失
        iou_loss = 1 - iou_matrix
        
        if self.reduction == 'mean':
            return iou_loss.mean()
        elif self.reduction == 'sum':
            return iou_loss.sum()
        else:
            return iou_loss
    
    def _compute_iou_matrix(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        计算两组边界框之间的IoU矩阵
        
        Args:
            boxes1 (torch.Tensor): 第一组边界框 [N, 4]
            boxes2 (torch.Tensor): 第二组边界框 [M, 4]
            
        Returns:
            torch.Tensor: IoU矩阵 [N, M]
        """
        N, M = len(boxes1), len(boxes2)
        iou_matrix = torch.zeros(N, M, device=boxes1.device)
        
        for i in range(N):
            for j in range(M):
                iou_matrix[i, j] = self._compute_iou(boxes1[i], boxes2[j])
        
        return iou_matrix
    
    def _compute_iou(self, box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
        """
        计算两个边界框的IoU
        
        Args:
            box1 (torch.Tensor): 第一个边界框 [4]
            box2 (torch.Tensor): 第二个边界框 [4]
            
        Returns:
            torch.Tensor: IoU值
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 计算交集
        x1_i = torch.max(x1_1, x1_2)
        y1_i = torch.max(y1_1, y1_2)
        x2_i = torch.min(x2_1, x2_2)
        y2_i = torch.min(y2_1, y2_2)
        
        # 检查是否有交集
        if x2_i <= x1_i or y2_i <= y1_i:
            return torch.tensor(0.0, device=box1.device)
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union


class FourierContourLoss(nn.Module):
    """
    傅里叶轮廓损失函数
    
    直接比较傅里叶系数生成的轮廓形状
    """
    
    def __init__(self, num_points: int = 100, lambda_shape: float = 1.0):
        """
        初始化轮廓损失函数
        
        Args:
            num_points (int): 轮廓采样点数
            lambda_shape (float): 形状损失权重
        """
        super().__init__()
        self.num_points = num_points
        self.lambda_shape = lambda_shape
    
    def forward(self, ft_pred: torch.Tensor, ft_target: torch.Tensor) -> torch.Tensor:
        """
        计算轮廓损失
        
        Args:
            ft_pred (torch.Tensor): 预测的傅里叶系数
            ft_target (torch.Tensor): 真实的傅里叶系数
            
        Returns:
            torch.Tensor: 轮廓损失
        """
        batch_size = ft_pred.shape[0]
        total_loss = 0
        
        for b in range(batch_size):
            pred_contour = self._generate_contour(ft_pred[b])
            target_contour = self._generate_contour(ft_target[b])
            
            # 计算轮廓形状损失
            shape_loss = self._compute_shape_loss(pred_contour, target_contour)
            total_loss += shape_loss
        
        return total_loss / max(batch_size, 1)
    
    def _generate_contour(self, ft_coeffs: torch.Tensor) -> torch.Tensor:
        """
        从傅里叶系数生成轮廓
        
        Args:
            ft_coeffs (torch.Tensor): 傅里叶系数
            
        Returns:
            torch.Tensor: 轮廓点 [num_points, 2]
        """
        coeffs = ft_coeffs.detach().cpu().numpy()
        try:
            x_curve, y_curve = generate_fourier_curve_from_coeffs(coeffs, self.num_points)
            contour = np.column_stack([x_curve, y_curve])
            return torch.from_numpy(contour).float().to(ft_coeffs.device)
        except:
            # 如果生成失败，返回零轮廓
            return torch.zeros(self.num_points, 2, device=ft_coeffs.device)
    
    def _compute_shape_loss(self, pred_contour: torch.Tensor, target_contour: torch.Tensor) -> torch.Tensor:
        """
        计算形状损失
        
        Args:
            pred_contour (torch.Tensor): 预测轮廓
            target_contour (torch.Tensor): 真实轮廓
            
        Returns:
            torch.Tensor: 形状损失
        """
        # 使用Chamfer距离或Hausdorff距离
        # 这里使用简单的L2距离
        if pred_contour.shape[0] != target_contour.shape[0]:
            # 如果点数不同，进行插值
            pred_contour = self._interpolate_contour(pred_contour, target_contour.shape[0])
        
        # 计算点对点的L2距离
        shape_loss = F.mse_loss(pred_contour, target_contour)
        
        return shape_loss
    
    def _interpolate_contour(self, contour: torch.Tensor, num_points: int) -> torch.Tensor:
        """
        插值轮廓到指定点数
        
        Args:
            contour (torch.Tensor): 输入轮廓
            num_points (int): 目标点数
            
        Returns:
            torch.Tensor: 插值后的轮廓
        """
        if contour.shape[0] == num_points:
            return contour
        
        # 使用线性插值
        indices = torch.linspace(0, contour.shape[0] - 1, num_points)
        indices_floor = indices.floor().long()
        indices_ceil = torch.clamp(indices.ceil().long(), 0, contour.shape[0] - 1)
        
        alpha = indices - indices_floor.float()
        alpha = alpha.unsqueeze(-1)
        
        interpolated = (1 - alpha) * contour[indices_floor] + alpha * contour[indices_ceil]
        
        return interpolated
