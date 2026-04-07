#!/usr/bin/env python3
"""
最简单的batch测试 - 直接从训练过程中检查第一个batch
"""
from ultralytics import YOLO
import torch

# 猴子补丁：在第一个batch时打印详细信息
first_batch_checked = False

def patch_loss_function():
    from ultralytics.utils import loss
    
    original_call = loss.v8DetectionLoss.__call__
    
    def debug_call(self, preds, batch):
        global first_batch_checked
        
        if not first_batch_checked:
            print("\n" + "="*80)
            print("🔍 检查第一个训练batch")
            print("="*80)
            
            # 检查batch内容
            print(f"\nBatch keys: {list(batch.keys())}")
            print(f"Image shape: {batch['img'].shape}")
            
            if 'cls' in batch:
                print(f"\n类别信息:")
                print(f"  shape: {batch['cls'].shape}")
                print(f"  unique classes: {batch['cls'].unique().tolist()}")
                print(f"  num objects: {len(batch['cls'])}")
            
            if 'bboxes' in batch:
                bboxes = batch['bboxes']
                print(f"\nBbox信息:")
                print(f"  shape: {bboxes.shape}")
                print(f"  前5个bbox:")
                for i in range(min(5, len(bboxes))):
                    bbox = bboxes[i]
                    print(f"    [{i}] {bbox.tolist()}")
                    
                    # 检查是否归一化
                    if bbox.max() > 1.5:
                        print(f"      ❌ 未归一化！")
                    else:
                        # 转换为像素
                        w_px = bbox[2].item() * 640
                        h_px = bbox[3].item() * 640
                        print(f"      → 像素尺寸: {w_px:.1f}×{h_px:.1f} px")
                
                print(f"\nBbox统计:")
                widths = bboxes[:, 2] * 640
                heights = bboxes[:, 3] * 640
                print(f"  宽度(px): min={widths.min():.1f}, max={widths.max():.1f}, mean={widths.mean():.1f}")
                print(f"  高度(px): min={heights.min():.1f}, max={heights.max():.1f}, mean={heights.mean():.1f}")
            
            if 'batch_idx' in batch:
                print(f"\nBatch索引: {batch['batch_idx'].unique().tolist()}")
            
            print("="*80)
            first_batch_checked = True
        
        # 调用原始loss函数
        return original_call(self, preds, batch)
    
    loss.v8DetectionLoss.__call__ = debug_call
    print("✅ Loss函数调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🧪 简单Batch测试")
    print("="*80)
    print("将在第一个batch时打印详细信息")
    print("="*80)
    
    # 应用补丁
    patch_loss_function()
    
    # 加载模型并训练1个epoch（只是为了获取第一个batch）
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,  # batch=4以获取多个样本
            imgsz=640,
            device=0,
            workers=0,
            name='batch_test',
            verbose=False,  # 减少其他输出
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
    except KeyboardInterrupt:
        print("\n手动中断（已获取所需信息）")
    
    print("\n✅ Batch检查完成！")

