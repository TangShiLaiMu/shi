#!/usr/bin/env python3
"""
Minimal test to verify the EdgeAware shape fix
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn

def test_edgeaware_shape_fix():
    """Test EdgeAware shape splitting without full training"""
    
    try:
        print("=" * 60)
        print("Testing EdgeAware Shape Fix (Minimal)")
        print("=" * 60)
        
        # Import our fixed loss function
        from ultralytics.utils.shape_aware_loss import EdgeAwareDetectionLoss
        from ultralytics.nn.modules.head_edgeaware_ft import EdgeAwareFTDetect
        
        print("✓ Successfully imported EdgeAwareDetectionLoss and EdgeAwareFTDetect")
        
        # Create a mock model
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.nc = 3  # number of classes
                self.reg_max = 16  # regression max
                
        mock_model = MockModel()
        mock_model.model = [None] * 10  # dummy layers
        
        # Create the EdgeAwareFTDetect head
        head = EdgeAwareFTDetect(nc=3, ft_coef=8, ec=0.3, edge_ch=128, ch=[256, 512, 1024])
        mock_model.model[-1] = head  # Set as the last layer
        
        print(f"✓ Created EdgeAwareFTDetect head: ft_length={head.ft_length}")
        
        # Create the loss function
        loss_fn = EdgeAwareDetectionLoss(mock_model)
        
        print(f"✓ Created EdgeAwareDetectionLoss")
        print(f"  - nc: {loss_fn.nc}")
        print(f"  - reg_max: {loss_fn.reg_max}")
        print(f"  - ft_length: {loss_fn.ft_length}")
        
        # Create mock predictions in EdgeAwareFTDetect format
        batch_size = 2
        predictions = []
        
        # For 3 scales in YOLO
        scales = [(80, 80), (40, 40), (20, 20)]
        for h, w in scales:
            # EdgeAwareFTDetect format: [bbox(64) + fourier(34) + cls(3)] = 101 channels
            bbox_channels = loss_fn.reg_max * 4  # 64
            ft_channels = loss_fn.ft_length      # 34
            cls_channels = loss_fn.nc            # 3
            total_channels = bbox_channels + ft_channels + cls_channels  # 101
            
            pred = torch.randn(batch_size, total_channels, h, w)
            predictions.append(pred)
            print(f"  Scale {h}x{w}: prediction shape {pred.shape}")
        
        print(f"\n✓ Created mock predictions with {total_channels} channels each")
        
        # Test the split function
        standard_preds, ft_preds = loss_fn._split_edgeaware_predictions(predictions)
        
        print(f"\n✓ Successfully split predictions:")
        print(f"  Standard predictions: {len(standard_preds)} scales")
        for i, pred in enumerate(standard_preds):
            print(f"    Scale {i}: {pred.shape}")
        
        print(f"  Fourier predictions: {len(ft_preds)} scales")
        for i, pred in enumerate(ft_preds):
            print(f"    Scale {i}: {pred.shape}")
        
        # Verify the standard predictions have the right shape for YOLO loss
        expected_standard_channels = loss_fn.nc + loss_fn.reg_max * 4  # 67
        for i, pred in enumerate(standard_preds):
            actual_channels = pred.shape[1]
            if actual_channels == expected_standard_channels:
                print(f"  ✓ Scale {i}: {actual_channels} channels matches expected {expected_standard_channels}")
            else:
                print(f"  ✗ Scale {i}: {actual_channels} channels != expected {expected_standard_channels}")
                return False
        
        print("\n" + "=" * 60)
        print("✓ EdgeAware Shape Fix Test PASSED!")
        print("The shape mismatch issue has been resolved.")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print("=" * 60)
        print(f"✗ Test failed with error: {e}")
        print("Error type:", type(e).__name__)
        import traceback
        traceback.print_exc()
        print("=" * 60)
        return False

if __name__ == "__main__":
    success = test_edgeaware_shape_fix()
    sys.exit(0 if success else 1)
