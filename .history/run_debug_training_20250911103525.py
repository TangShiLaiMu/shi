#!/usr/bin/env python3
"""
Debug training script to see what's happening with shape splitting
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from ultralytics import YOLO

def debug_training():
    """Run training with debugging to see shape issues"""
    
    try:
        print("=" * 60)
        print("DEBUG: Starting EdgeAware Training with Debug Info")
        print("=" * 60)
        
        # Load the EdgeAware model configuration
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        
        print(f"Model loaded: {type(model.model)}")
        
        # Check detection head configuration
        if hasattr(model.model, 'model') and len(model.model.model) > 0:
            head = model.model.model[-1]
            print(f"Detection head: {type(head).__name__}")
            if hasattr(head, 'nc'):
                print(f"  nc (classes): {head.nc}")
            if hasattr(head, 'ft_coef'):
                print(f"  ft_coef: {head.ft_coef}")
            if hasattr(head, 'ft_length'):
                print(f"  ft_length: {head.ft_length}")
            if hasattr(head, 'reg_max'):
                print(f"  reg_max: {head.reg_max}")
        
        print("\nStarting training with CPU and small batch...")
        
        # Train for 1 epoch with minimal settings
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=1,  # Single batch to simplify debugging
            imgsz=320,  # Smaller image size 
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
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print("=" * 60)
        print(f"Training failed: {e}")
        print("Error type:", type(e).__name__)
        import traceback
        traceback.print_exc()
        print("=" * 60)
        return False

if __name__ == "__main__":
    success = debug_training()
    sys.exit(0 if success else 1)
