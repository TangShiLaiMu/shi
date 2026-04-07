#!/usr/bin/env python3
"""
测试：修复后的stride是否正常
"""
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

original_preprocess = loss_module.v8DetectionLoss.preprocess

debug_count = 0

def debug_preprocess(self, targets, batch_size, scale_tensor):
    """调试版preprocess"""
    global debug_count
    debug_count += 1
    
    if debug_count == 1:  # 只打印第1次
        print(f"\n{'='*80}")
        print(f"🔍 修复后的preprocess检查")
        print(f"{'='*80}")
        print(f"📊 scale_tensor: {scale_tensor}")
        print(f"  dtype: {scale_tensor.dtype}")
        print(f"  is_zero: {(scale_tensor == 0).all().item()}")
        
        if (scale_tensor == 0).all():
            print(f"  ❌ scale_tensor仍然是全0！")
            print(f"\n📏 检查self.stride:")
            print(f"  self.stride: {self.stride}")
            print(f"  self.stride type: {type(self.stride)}")
        else:
            print(f"  ✅ scale_tensor正常！")
        
        print(f"{'='*80}\n")
    
    result = original_preprocess(self, targets, batch_size, scale_tensor)
    
    if debug_count == 1:
        print(f"📤 preprocess输出:")
        print(f"  result shape: {result.shape}")
        
        # 检查第一个batch的输出
        if len(result) > 0 and len(result[0]) > 0:
            batch0 = result[0]
            nonzero_mask = (batch0 != 0).any(dim=1)
            nonzero_count = nonzero_mask.sum().item()
            
            print(f"  Batch 0 非零行数: {nonzero_count}")
            
            if nonzero_count > 0:
                first_box = batch0[nonzero_mask][0]
                print(f"  第一个bbox: cls={first_box[0].item():.0f}, xyxy=[{first_box[1]:.1f}, {first_box[2]:.1f}, {first_box[3]:.1f}, {first_box[4]:.1f}]")
                
                if (first_box[1:5] == 0).all():
                    print(f"  ❌ bbox坐标仍然是全0！")
                else:
                    print(f"  ✅ bbox坐标正常！")
            else:
                print(f"  ⚠️  所有行都是0")
        
        print(f"{'='*80}\n")
    
    return result

loss_module.v8DetectionLoss.preprocess = debug_preprocess

if __name__ == '__main__':
    print("="*80)
    print("🧪 测试stride修复")
    print("="*80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='test_stride_fix',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
        )
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")

