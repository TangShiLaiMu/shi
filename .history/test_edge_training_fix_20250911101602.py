#!/usr/bin/env python3
"""
Test script to verify the EdgeAware training fix
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from ultralytics import YOLO

def test_edge_training():
    """Test EdgeAware model training with the fix"""
    
    try:
        print("=" * 60)
        print("Testing EdgeAware Training Fix")
        print("=" * 60)
        
        # Load the EdgeAware model configuration
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        
        print(f"Model loaded successfully")
        print(f"Model type: {type(model.model)}")
        
        # Check if the model has EdgeAwareFTDetect head
        if hasattr(model.model, 'model') and len(model.model.model) > 0:
            head = model.model.model[-1]
            print(f"Detection head type: {type(head).__name__}")
            
            # Check if using shape-aware loss
            if hasattr(model.model, 'criterion'):
                criterion = model.model.criterion
                print(f"Loss function type: {type(criterion).__name__}")
            else:
                print("No criterion found yet (will be initialized during training)")
        
        print("\nStarting training...")
        
        # Train for 1 epoch with minimal settings
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=2,  # Smaller batch size to reduce memory usage
            imgsz=320,  # Smaller image size for testing
            workers=0,
            device='cpu',
            patience=50,
            close_mosaic=70,
            cos_lr=True,
            lr0=0.001,
            verbose=True
        )
        
        print("=" * 60)
        print("Training completed successfully!")
        print("The fix for EdgeAware model shape mismatch is working!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print("=" * 60)
        print(f"Training failed with error: {e}")
        print("Error type:", type(e).__name__)
        import traceback
        traceback.print_exc()
        print("=" * 60)
        return False

if __name__ == "__main__":
    success = test_edge_training()
    sys.exit(0 if success else 1)
