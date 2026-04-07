#!/usr/bin/env python3
"""
Simple test to verify imports are working
"""

try:
    print("Testing import of PERSISTENT_CACHE...")
    from ultralytics.utils import PERSISTENT_CACHE
    print(f"✓ PERSISTENT_CACHE imported successfully: {type(PERSISTENT_CACHE)}")
    
    print("\nTesting import of EdgeAwareDetectionLoss...")
    from ultralytics.utils.shape_aware_loss import EdgeAwareDetectionLoss
    print(f"✓ EdgeAwareDetectionLoss imported successfully: {type(EdgeAwareDetectionLoss)}")
    
    print("\nTesting import of EdgeAwareFTDetect...")
    from ultralytics.nn.modules.head_edgeaware_ft import EdgeAwareFTDetect
    print(f"✓ EdgeAwareFTDetect imported successfully: {type(EdgeAwareFTDetect)}")
    
    print("\nAll imports successful! The fix should work.")
    
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
