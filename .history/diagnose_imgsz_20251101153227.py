#!/usr/bin/env python3
"""
诊断：检查imgsz为什么是0
"""
import torch
from ultralytics.utils import loss as loss_module

original_call = loss_module.v8DetectionLoss.__call__

debug_count = 0

def debug_call(self, preds, batch):
    """调试版__call__"""
    global debug_count
    debug_count += 1
    
    if debug_count <= 3:
        print(f"\n{'='*80}")
        print(f"📥 v8DetectionLoss.__call__ (调用#{debug_count})")
        print(f"{'='*80}")
        
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        if isinstance(feats, list) and len(feats) == 6:
            feats = feats[:3]
        
        if feats and len(feats) > 0:
            print(f"📊 feats信息:")
            for i, feat in enumerate(feats):
                print(f"  feats[{i}] shape: {feat.shape} (expect [batch, channels, H, W])")
            
            print(f"\n📏 stride信息:")
            print(f"  self.stride: {self.stride}")
            if hasattr(self, 'stride') and self.stride is not None:
                print(f"  self.stride type: {type(self.stride)}")
                print(f"  self.stride[0]: {self.stride[0]}")
            
            pred_scores, pred_distri = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
                (self.nc, self.reg_max * 4), 1
            )
            dtype = pred_scores.dtype
            
            print(f"\n🔢 imgsz计算:")
            print(f"  feats[0].shape: {feats[0].shape}")
            print(f"  feats[0].shape[2:]: {feats[0].shape[2:]}")
            print(f"  dtype: {dtype}")
            
            imgsz_tensor = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)
            print(f"  torch.tensor(shape[2:], dtype={dtype}): {imgsz_tensor}")
            print(f"  self.stride[0]: {self.stride[0]}")
            
            imgsz = imgsz_tensor * self.stride[0]
            print(f"  imgsz = shape[2:] * stride[0]: {imgsz}")
            print(f"  imgsz[[1, 0, 1, 0]]: {imgsz[[1, 0, 1, 0]]}")
            
            print(f"{'='*80}\n")
        else:
            print(f"  ⚠️  feats为空或长度为0！")
            print(f"{'='*80}\n")
    
    return original_call(self, preds, batch)

loss_module.v8DetectionLoss.__call__ = debug_call

if __name__ == '__main__':
    from ultralytics import YOLO
    
    print("="*80)
    print("🔍 诊断imgsz计算")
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
            name='diagnose_imgsz',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
        )
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


"""
诊断：检查imgsz为什么是0
"""
import torch
from ultralytics.utils import loss as loss_module

original_call = loss_module.v8DetectionLoss.__call__

debug_count = 0

def debug_call(self, preds, batch):
    """调试版__call__"""
    global debug_count
    debug_count += 1
    
    if debug_count <= 3:
        print(f"\n{'='*80}")
        print(f"📥 v8DetectionLoss.__call__ (调用#{debug_count})")
        print(f"{'='*80}")
        
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        if isinstance(feats, list) and len(feats) == 6:
            feats = feats[:3]
        
        if feats and len(feats) > 0:
            print(f"📊 feats信息:")
            for i, feat in enumerate(feats):
                print(f"  feats[{i}] shape: {feat.shape} (expect [batch, channels, H, W])")
            
            print(f"\n📏 stride信息:")
            print(f"  self.stride: {self.stride}")
            if hasattr(self, 'stride') and self.stride is not None:
                print(f"  self.stride type: {type(self.stride)}")
                print(f"  self.stride[0]: {self.stride[0]}")
            
            pred_scores, pred_distri = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
                (self.nc, self.reg_max * 4), 1
            )
            dtype = pred_scores.dtype
            
            print(f"\n🔢 imgsz计算:")
            print(f"  feats[0].shape: {feats[0].shape}")
            print(f"  feats[0].shape[2:]: {feats[0].shape[2:]}")
            print(f"  dtype: {dtype}")
            
            imgsz_tensor = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)
            print(f"  torch.tensor(shape[2:], dtype={dtype}): {imgsz_tensor}")
            print(f"  self.stride[0]: {self.stride[0]}")
            
            imgsz = imgsz_tensor * self.stride[0]
            print(f"  imgsz = shape[2:] * stride[0]: {imgsz}")
            print(f"  imgsz[[1, 0, 1, 0]]: {imgsz[[1, 0, 1, 0]]}")
            
            print(f"{'='*80}\n")
        else:
            print(f"  ⚠️  feats为空或长度为0！")
            print(f"{'='*80}\n")
    
    return original_call(self, preds, batch)

loss_module.v8DetectionLoss.__call__ = debug_call

if __name__ == '__main__':
    from ultralytics import YOLO
    
    print("="*80)
    print("🔍 诊断imgsz计算")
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
            name='diagnose_imgsz',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
        )
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

