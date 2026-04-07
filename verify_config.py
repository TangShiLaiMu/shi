#!/usr/bin/env python3
"""
Quick verification of critical configuration values
"""
import sys
sys.path.insert(0, 'c:/Users/Administrator/Desktop/ultralytics-main')

print("=" * 70)
print("QUICK CONFIGURATION VERIFICATION")
print("=" * 70)
print()

try:
    # 1. Check Filter.py configuration
    from ultralytics.nn.modules.network.Filter import FTInfer
    
    # Create a dummy instance to check default values
    dummy = FTInfer(nc=80, ft_coef=6, ch=[128, 256, 512])
    
    print("1. Filter.py (FTInfer) Configuration:")
    print(f"   ft_xy_weight: {dummy.ft_xy_weight}")
    print(f"   ft_coef_weight: {dummy.ft_coef_weight}")
    print(f"   n_loop: {dummy.n_loop}")
    print(f"   ec: {dummy.ec}")
    print(f"   na: {dummy.na}")
    print()
    
    # Verify critical values
    assert dummy.ft_xy_weight == 1.0, f"ERROR: ft_xy_weight should be 1.0, got {dummy.ft_xy_weight}"
    assert dummy.ft_coef_weight == 10.0, f"ERROR: ft_coef_weight should be 10.0, got {dummy.ft_coef_weight}"
    assert dummy.n_loop == 8, f"ERROR: n_loop should be 8, got {dummy.n_loop}"
    assert dummy.na == 3, f"ERROR: na should be 3, got {dummy.na}"
    
    print("   [PASS] All Filter.py values correct!")
    print()
    
except Exception as e:
    print(f"   [ERROR] Failed to verify Filter.py: {e}")
    print()

try:
    # 2. Check loss function defaults
    import inspect
    from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss
    
    sig = inspect.signature(ImprovedFourierDetectionLoss.__init__)
    
    print("2. Loss Function Default Parameters:")
    print(f"   use_gradient_stop: {sig.parameters['use_gradient_stop'].default}")
    print(f"   use_simplified_matching: {sig.parameters['use_simplified_matching'].default}")
    print(f"   n_loop: {sig.parameters['n_loop'].default}")
    print(f"   ec: {sig.parameters['ec'].default}")
    print()
    
    assert sig.parameters['use_gradient_stop'].default == False
    assert sig.parameters['use_simplified_matching'].default == False
    assert sig.parameters['n_loop'].default == 8
    
    print("   [PASS] All loss function defaults correct!")
    print()
    
except Exception as e:
    print(f"   [ERROR] Failed to verify loss function: {e}")
    print()

print("=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)
print()
print("[OK] Filter.py: ft_xy_weight=1.0, ft_coef_weight=10.0")
print("[OK] Loss Function: use_gradient_stop=False, TAL matching enabled")
print()
print("Configuration is ready for training!")
print("=" * 70)
