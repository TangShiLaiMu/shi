"""
Test script for DetectWithFourier single-head forward pass.

This script verifies that the single-head model can:
1. Initialize correctly
2. Perform forward pass in training mode
3. Perform forward pass in inference mode
4. Output correct tensor shapes
"""

import torch
import sys
from pathlib import Path

# Add ultralytics to path
ROOT = Path(__file__).resolve().parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO


def test_model_creation():
    """Test model creation from YAML."""
    print("\n" + "="*80)
    print("Test 1: Model Creation")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-SingleHead.yaml')
        print("✅ Model created successfully")
        print(f"   Model type: {type(model.model)}")
        
        # Check for DetectWithFourier head
        has_detect_with_fourier = False
        for m in model.model.modules():
            if type(m).__name__ == 'DetectWithFourier':
                has_detect_with_fourier = True
                print(f"✅ Found DetectWithFourier head:")
                print(f"   - nc={m.nc}, ft_num={m.ft_num}")
                print(f"   - no_det={m.no_det}, no_ft={m.no_ft}, no={m.no}")
                print(f"   - stride={m.stride}")
                break
        
        if not has_detect_with_fourier:
            print("❌ DetectWithFourier head not found!")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_forward():
    """Test forward pass in training mode."""
    print("\n" + "="*80)
    print("Test 2: Training Mode Forward Pass")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-SingleHead.yaml')
        model.model.train()
        
        # Create dummy input
        batch_size = 2
        img_size = 640
        x = torch.randn(batch_size, 3, img_size, img_size)
        
        print(f"Input shape: {x.shape}")
        
        # Forward pass
        with torch.no_grad():
            output = model.model(x)
        
        print(f"✅ Forward pass successful")
        print(f"   Output type: {type(output)}")
        
        if isinstance(output, list):
            print(f"   Number of scales: {len(output)}")
            for i, pred in enumerate(output):
                print(f"   Scale {i}: {pred.shape}")
                # Expected: [B, no, H, W] where no = no_det + no_ft
                expected_h = img_size // (8 * (2 ** i))
                expected_w = expected_h
                print(f"      Expected spatial: [{expected_h}, {expected_w}]")
        
        return True
    except Exception as e:
        print(f"❌ Training forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference_forward():
    """Test forward pass in inference mode."""
    print("\n" + "="*80)
    print("Test 3: Inference Mode Forward Pass")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-SingleHead.yaml')
        model.model.eval()
        
        # Create dummy input
        batch_size = 2
        img_size = 640
        x = torch.randn(batch_size, 3, img_size, img_size)
        
        print(f"Input shape: {x.shape}")
        
        # Forward pass
        with torch.no_grad():
            output = model.model(x)
        
        print(f"✅ Forward pass successful")
        print(f"   Output type: {type(output)}")
        
        if isinstance(output, tuple):
            decoded, raw = output
            print(f"   Decoded output shape: {decoded.shape}")
            print(f"   Raw output type: {type(raw)}")
            if isinstance(raw, list):
                print(f"   Raw output scales: {len(raw)}")
                for i, r in enumerate(raw):
                    print(f"      Scale {i}: {r.shape}")
            
            # Check decoded output format
            # Expected: [B, anchors, 4 + nc + 2*ft_num]
            print(f"\n   Decoded output breakdown:")
            print(f"   - Batch: {decoded.shape[0]}")
            print(f"   - Anchors: {decoded.shape[1]}")
            print(f"   - Outputs: {decoded.shape[2]}")
            print(f"     (4=bbox, 8=classes, 8=fourier(2*4))")
        
        return True
    except Exception as e:
        print(f"❌ Inference forward failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_output_shapes():
    """Test that output shapes are correct."""
    print("\n" + "="*80)
    print("Test 4: Output Shape Verification")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-SingleHead.yaml')
        model.model.eval()
        
        batch_size = 2
        img_size = 640
        nc = 8  # number of classes
        ft_num = 4  # number of Fourier terms
        
        x = torch.randn(batch_size, 3, img_size, img_size)
        
        with torch.no_grad():
            output = model.model(x)
        
        if isinstance(output, tuple):
            decoded, raw = output
            
            # Check decoded shape
            expected_outputs = 4 + nc + 2 * ft_num  # 4 + 8 + 8 = 20
            actual_outputs = decoded.shape[2]
            
            print(f"Expected output channels: {expected_outputs}")
            print(f"Actual output channels: {actual_outputs}")
            
            if actual_outputs == expected_outputs:
                print(f"✅ Output shape is correct!")
                print(f"   Breakdown: bbox(4) + classes({nc}) + fourier({2*ft_num}) = {expected_outputs}")
            else:
                print(f"❌ Output shape mismatch!")
                print(f"   Expected: {expected_outputs}, Got: {actual_outputs}")
                return False
        
        return True
    except Exception as e:
        print(f"❌ Shape verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("🧪 Testing DetectWithFourier Single-Head Model")
    print("="*80)
    
    tests = [
        ("Model Creation", test_model_creation),
        ("Training Forward", test_training_forward),
        ("Inference Forward", test_inference_forward),
        ("Output Shapes", test_output_shapes),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*80)
    print("📊 Test Summary")
    print("="*80)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {status}: {name}")
    
    total = len(results)
    passed_count = sum(1 for _, p in results if p)
    
    print(f"\n   Total: {passed_count}/{total} tests passed")
    
    if passed_count == total:
        print("\n🎉 All tests passed! Model is ready for training.")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
    
    print("="*80 + "\n")
    
    return passed_count == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

