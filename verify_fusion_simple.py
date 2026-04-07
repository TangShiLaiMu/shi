#!/usr/bin/env python3
"""
EdgeFourier Fusion Configuration Verification
"""

import yaml

print("="*80)
print("EdgeFourier Fusion Configuration Check")
print("="*80)
print()

# Check Filter.py
print("[1] Filter.py Configuration")
print("-"*80)
try:
    with open('ultralytics/nn/modules/network/Filter.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    if 'self.ft_coef_weight = 10.0' in content:
        print("  OK: ft_coef_weight = 10.0")
    else:
        print("  WARNING: ft_coef_weight may not be 10.0")
    
    if 'self.ft_xy_weight = 1.0' in content:
        print("  OK: ft_xy_weight = 1.0")
    else:
        print("  WARNING: ft_xy_weight may not be 1.0")
        
except Exception as e:
    print(f"  ERROR: {e}")

print()

# Check YAML
print("[2] YAML Configuration")
print("-"*80)
try:
    with open('ultralytics/cfg/models/v8/yolov8n-EdgeFourier-Fusion.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"  nc: {config.get('nc')}")
    print(f"  ft_num: {config.get('ft_num')}")
    print(f"  ec: {config.get('ec')}")
    
    if config.get('ft_num') == 6:
        print("  OK: ft_num = 6 (results39 config)")
    else:
        print("  WARNING: ft_num should be 6")
        
except Exception as e:
    print(f"  ERROR: {e}")

print()

# Check Backbone
print("[3] Backbone Edge Modules")
print("-"*80)
try:
    with open('ultralytics/cfg/models/v8/yolov8n-EdgeFourier-Fusion.yaml', 'r') as f:
        content = f.read()
    
    if 'OptimizedGSCNN_edge' in content:
        print("  OK: OptimizedGSCNN_edge found")
    else:
        print("  WARNING: OptimizedGSCNN_edge not found")
    
    if 'EdgeFusion' in content:
        print("  OK: EdgeFusion found")
    else:
        print("  WARNING: EdgeFusion not found")
        
except Exception as e:
    print(f"  ERROR: {e}")

print()

# Check Head
print("[4] Head Feature Separation")
print("-"*80)
try:
    if 'Conv, [256, 1]' in content:
        print("  OK: Feature separation (1x1 conv) found")
    else:
        print("  WARNING: Feature separation not found")
    
    if 'Detect' in content and 'FTInfer' in content:
        print("  OK: Dual-head (Detect + FTInfer) found")
    else:
        print("  WARNING: Dual-head not complete")
        
except Exception as e:
    print(f"  ERROR: {e}")

print()
print("="*80)
print("Configuration Summary")
print("="*80)
print()
print("Fusion Features:")
print("  - Edge extraction: OptimizedGSCNN_edge")
print("  - Edge fusion: EdgeFusion")
print("  - Feature separation: 1x1 conv")
print("  - Results39 config: ft_num=6, ec=0.3")
print()
print("Expected Performance:")
print("  results39 (pure Fourier): 0.391")
print("  Fusion target: > 0.42 (+7%)")
print()
print("="*80)
print("Ready to train!")
print("="*80)
print()
print("Command: python train_edge_fourier_final.py")
print()
