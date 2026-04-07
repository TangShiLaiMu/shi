# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Unified Fourier Detection Loss (YOLOv5-FT Style Single-Head Design)

Simplified version that extends v8DetectionLoss to handle Fourier coefficients.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors


class UnifiedFourierDetectionLoss(v8DetectionLoss):
    """
    Unified loss for DetectWithFourier (single-head design).
    
    Extends v8DetectionLoss to handle additional Fourier coefficient outputs.
    The model outputs: [bbox(4*reg_max) + classes(nc) + fourier(2*ft_num)]
    """
    
    def __init__(self, model, ft_num=4, ft_xy_weight=1.0, ft_coef_weight=0.1):
        """
        Initialize unified Fourier loss.
        
        Args:
            model: The detection model with DetectWithFourier head
            ft_num: Number of Fourier terms
            ft_xy_weight: Weight for Fourier center loss
            ft_coef_weight: Weight for Fourier coefficient loss
        """
        # Find DetectWithFourier head
        detect_head = None
        for m in model.modules():
            if type(m).__name__ == 'DetectWithFourier':
                detect_head = m
                break
        
        if detect_head is None:
            raise ValueError("❌ UnifiedFourierDetectionLoss requires DetectWithFourier head!")
        
        # Store Fourier parameters BEFORE parent init
        self.ft_num = ft_num
        self.no_ft = 2 * ft_num
        
        # 🔧 关键修复：临时保存完整的no值，让父类使用no_det
        full_no = detect_head.no  # 80 (total)
        detect_head_no_det = detect_head.no_det  # 72 (detection only)
        
        # 临时修改detect_head.no让父类使用正确的检测通道数
        detect_head.no = detect_head_no_det
        
        # Initialize parent with model (it will use detect_head.no = 72)
        super().__init__(model)
        
        # 恢复detect_head的原始no值
        detect_head.no = full_no
        
        # 现在self.no = 72 (父类设置的检测通道数)
        # 我们需要记住完整的通道数用于分割
        self.no_det = self.no  # 72 (detection only)
        self.no_full = full_no  # 80 (total including Fourier)
        
        # Fourier loss weights
        self.ft_xy_weight = ft_xy_weight
        self.ft_coef_weight = ft_coef_weight
        
        # Fourier loss functions
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        self.fourier_coef_loss = nn.SmoothL1Loss(reduction='mean')
        
        print(f"✅ [UnifiedFourierDetectionLoss] 初始化完成:")
        print(f"   - ft_num={ft_num}, no_det={self.no_det}, no_ft={self.no_ft}, no_full={self.no_full}")
        print(f"   - ft_xy_weight={ft_xy_weight}, ft_coef_weight={ft_coef_weight}")
    
    def __call__(self, preds, batch):
        """
        Compute unified loss.
        
        Args:
            preds: List of predictions [B, no, H, W] where no = no_det + no_ft
            batch: Batch dictionary
        
        Returns:
            tuple: (total_loss, loss_items)
        """
        device = preds[0].device
        batch_size = preds[0].shape[0]
        
        # Split predictions into detection and Fourier parts
        pred_det = []
        pred_ft = []
        
        for p in preds:
            # p shape: [B, no, H, W] where no = no_det + no_ft
            pred_det.append(p[:, :self.no_det, :, :])  # [B, no_det, H, W]
            pred_ft.append(p[:, self.no_det:, :, :])   # [B, no_ft, H, W]
        
        # 1. Compute detection loss using parent class
        det_loss, det_loss_items = super().__call__(pred_det, batch)
        
        # 2. Compute Fourier loss (simplified for now)
        ft_loss, ft_loss_items = self._compute_fourier_loss(pred_ft, batch)
        
        # 3. Combine losses
        total_loss = det_loss + ft_loss
        
        # Combine loss items: [box, cls, dfl, ft_xy, ft_coef]
        loss_items = torch.cat([
            det_loss_items,
            torch.tensor([ft_loss_items['ft_xy'], ft_loss_items['ft_coef']], device=device)
        ])
        
        return total_loss, loss_items
    
    def _compute_fourier_loss(self, pred_ft, batch):
        """
        Compute Fourier loss (simplified version).
        
        For a complete implementation with loop_loss and cm normalization,
        see YOLOV5FT_VS_OUR_IMPLEMENTATION.md
        """
        device = pred_ft[0].device
        
        # Check if Fourier targets exist
        if 'fourier_targets' not in batch or batch['fourier_targets'].shape[0] == 0:
            return torch.tensor(0.0, device=device), {'ft_xy': 0.0, 'ft_coef': 0.0}
        
        # For now, return zero loss (placeholder)
        # TODO: Implement proper target matching and loss calculation
        ft_xy_loss = torch.tensor(0.0, device=device)
        ft_coef_loss = torch.tensor(0.0, device=device)
        
        return (ft_xy_loss * self.ft_xy_weight + ft_coef_loss * self.ft_coef_weight), {
            'ft_xy': ft_xy_loss.item(),
            'ft_coef': ft_coef_loss.item()
        }

