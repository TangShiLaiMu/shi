#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

print("Starting simple EdgeAware test...")

try:
    from ultralytics import YOLO
    print("YOLO imported successfully")
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    print("Model created")
    
    # Check model head
    head = model.model.model[-1]
    print(f"Head type: {type(head).__name__}")
    print(f"Head nc: {getattr(head, 'nc', 'N/A')}")
    print(f"Head ft_coef: {getattr(head, 'ft_coef', 'N/A')}")
    print(f"Head ft_length: {getattr(head, 'ft_length', 'N/A')}")
    print(f"Head reg_max: {getattr(head, 'reg_max', 'N/A')}")
    
    print("Starting training...")
    results = model.train(
        data='datasets/safe.yaml',
        epochs=1,
        batch=1,
        imgsz=320,
        workers=0,
        device='cpu',
        verbose=True
    )
    print("Training completed!")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
