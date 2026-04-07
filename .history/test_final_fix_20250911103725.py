#!/usr/bin/env python3
"""
Test the final fix for EdgeAware training
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch

def test_edgeaware_final_fix():
    """Test the EdgeAware fix with simplified approach"""
    
    try:
        print("=" * 60)
        print("Testing Final EdgeAware Fix")
        print("=" * 60)
        
        from ultralytics.nn.modules.head_edgeaware_ft import EdgeAwareFTDetect
        
        # Create EdgeAwareFTDetect head
        head = EdgeAwareFTDetect(nc=3, ft_coef=8, ec=0.3, edge_ch=128, ch=[256, 512, 1024])
        
        print(f"Created EdgeAwareFTDetect:")
        print(f"  nc: {head.nc}")
        print(f"  ft_coef: {head.ft_coef}")
        print(f"  ft_length: {head.ft_length}")
        print(f"  reg_max: {head.reg_max}")
        
        # Create mock inputs
        batch_size = 2
        inputs = []
        scales = [(80, 80), (40, 40), (20, 20)]
        
        for i, (h, w) in enumerate(scales):
            ch = [256, 512, 1024][i]
            inp = torch.randn(batch_size, ch, h, w)
            inputs.append(inp)
        
        print(f"\nCreated mock inputs:")
        for i, inp in enumerate(inputs):
            print(f"  Scale {i}: {inp.shape}")
        
        # Test training mode
        print(f"\n--- Testing Training Mode ---")
        head.train()
        train_outputs = head(inputs)
        
        print(f"Training outputs:")
        expected_train_channels = head.nc + head.reg_max * 4  # Standard YOLO format
        for i, out in enumerate(train_outputs):
            print(f"  Scale {i}: {out.shape} (expected channels: {expected_train_channels})")
            if out.shape[1] == expected_train_channels:
                print(f"    ✓ Correct shape for training")
            else:
                print(f"    ✗ Wrong shape for training")
                return False
        
        # Test evaluation mode
        print(f"\n--- Testing Evaluation Mode ---")
        head.eval()
        eval_outputs = head(inputs)
        
        print(f"Evaluation outputs:")
        expected_eval_channels = head.reg_max * 4 + head.ft_length + head.nc  # Full format
        for i, out in enumerate(eval_outputs):
            print(f"  Scale {i}: {out.shape} (expected channels: {expected_eval_channels})")
            if out.shape[1] == expected_eval_channels:
                print(f"    ✓ Correct shape for evaluation")
            else:
                print(f"    ✗ Wrong shape for evaluation")
                return False
        
        print("\n" + "=" * 60)
        print("✓ EdgeAware Final Fix Test PASSED!")
        print("Training mode outputs standard YOLO format")
        print("Evaluation mode outputs full EdgeAware format")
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
    success = test_edgeaware_final_fix()
    if success:
        print("\n🎉 The EdgeAware training fix should now work!")
        print("You can now run training without the shape mismatch error.")
    else:
        print("\n❌ The fix still needs work.")
    
    sys.exit(0 if success else 1)
