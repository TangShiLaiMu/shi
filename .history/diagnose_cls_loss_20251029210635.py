#!/usr/bin/env python3
"""
诊断cls_loss为什么这么高
"""
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module
import torch

original_call = loss_module.v8DetectionLoss.__call__

debug_count = 0

def debug_loss(self, preds, batch):
    """调试版损失计算"""
    global debug_count
    debug_count += 1
    
    # 调用原始损失函数
    loss_value, loss_items = original_call(self, preds, batch)
    
    if debug_count <= 3:
        print(f"\n{'='*80}")
        print(f"📊 损失详情 (batch #{debug_count})")
        print(f"{'='*80}")
        print(f"  总损失: {loss_value.item():.4f}")
        print(f"  box_loss: {loss_items[0].item():.4f}")
        print(f"  cls_loss: {loss_items[1].item():.4f}")
        print(f"  dfl_loss: {loss_items[2].item():.4f}")
        
        # 检查损失的量级
        if loss_items[1] > 1000:
            print(f"\n⚠️  cls_loss异常高！正常应该在0.5-5.0之间")
            print(f"  cls_loss / batch_size = {loss_items[1].item() / batch['img'].shape[0]:.2f}")
            print(f"  可能原因：")
            print(f"    1. 损失没有正确归一化（除以目标数量）")
            print(f"    2. 负样本损失过高（背景类预测错误）")
            print(f"    3. 类别标签超出范围")
        
        print(f"\n📊 batch信息:")
        print(f"  batch_size: {batch['img'].shape[0]}")
        print(f"  总GT数量: {len(batch['cls'])}")
        print(f"  类别分布: {torch.bincount(batch['cls'].squeeze().long()).tolist()[:10]}")
        
        print(f"{'='*80}\n")
    
    return loss_value, loss_items

loss_module.v8DetectionLoss.__call__ = debug_loss

if __name__ == '__main__':
    print("="*80)
    print("🔍 诊断cls_loss")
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
            name='diagnose_cls_loss',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
        )
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
