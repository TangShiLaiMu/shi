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
        
        # Store Fourier parameters
        self.ft_num = ft_num
        self.no_ft = 2 * ft_num
        
        # Initialize parent with model (it will use detect_head's parameters)
        super().__init__(model)
        
        # Override self.no to include Fourier channels
        # Parent init sets self.no = nc + reg_max * 4
        # We need to add Fourier channels
        self.no_det = self.no  # Save detection-only output size
        self.no = self.no_det + self.no_ft  # Total output size
        
        # Fourier loss weights
        self.ft_xy_weight = ft_xy_weight
        self.ft_coef_weight = ft_coef_weight
        
        # Fourier loss functions
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        self.fourier_coef_loss = nn.SmoothL1Loss(reduction='mean')
        
        print(f"✅ [UnifiedFourierDetectionLoss] 初始化完成:")
        print(f"   - ft_num={ft_num}, no_det={self.no_det}, no_ft={self.no_ft}")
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

