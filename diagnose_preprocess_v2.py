#!/usr/bin/env python3
"""
精确诊断：检查v8DetectionLoss.preprocess的输入和输出
"""
import torch

# Monkey patch preprocess函数
from ultralytics.utils import loss as loss_module

original_preprocess = loss_module.v8DetectionLoss.preprocess

debug_count = 0

def debug_preprocess(self, targets, batch_size, scale_tensor):
    """调试版preprocess"""
    global debug_count
    debug_count += 1
    
    if debug_count <= 5:  # 只打印前5次
        print(f"\n{'='*80}")
        print(f"📥 preprocess输入 (调用#{debug_count})")
        print(f"{'='*80}")
        print(f"📊 targets信息:")
        print(f"  shape: {targets.shape}")
        print(f"  dtype: {targets.dtype}")
        print(f"  device: {targets.device}")
        print(f"  batch_size: {batch_size}")
        print(f"  scale_tensor: {scale_tensor}")
        
        if len(targets) > 0:
            print(f"\n📦 前5行targets:")
            for i in range(min(5, len(targets))):
                row = targets[i]
                print(f"  [{i}] batch_idx={row[0].item():.0f}, cls={row[1].item():.0f}, bbox=[{row[2]:.3f}, {row[3]:.3f}, {row[4]:.3f}, {row[5]:.3f}]")
            
            # 检查targets的列数
            nl, ne = targets.shape
            print(f"\n📏 targets维度:")
            print(f"  nl (目标数量): {nl}")
            print(f"  ne (列数): {ne}")
            print(f"  预期列数: 6 (batch_idx + cls + xywh)")
            
            # 检查batch_idx
            batch_indices = targets[:, 0]
            print(f"\n🔢 batch_idx统计:")
            print(f"  unique values: {batch_indices.unique().tolist()}")
            print(f"  min: {batch_indices.min().item()}")
            print(f"  max: {batch_indices.max().item()}")
            
            # 检查每个batch的目标数
            print(f"\n📊 每个batch的目标数:")
            for j in range(batch_size):
                count = (batch_indices == j).sum().item()
                print(f"  batch {j}: {count} 个")
        else:
            print(f"  ⚠️  targets为空！")
    
    # 调用原始preprocess
    result = original_preprocess(self, targets, batch_size, scale_tensor)
    
    if debug_count <= 5:
        print(f"\n📤 preprocess输出:")
        print(f"  result shape: {result.shape}")
        print(f"  result dtype: {result.dtype}")
        print(f"  result device: {result.device}")
        
        # 检查每个batch的输出
        for b_idx in range(min(2, result.shape[0])):  # 只检查前2个batch
            batch_result = result[b_idx]  # [max_objs, 5]
            
            # 找出非零行
            nonzero_mask = (batch_result != 0).any(dim=1)
            nonzero_count = nonzero_mask.sum().item()
            
            print(f"\n  Batch {b_idx}:")
            print(f"    非零行数: {nonzero_count}")
            
            if nonzero_count > 0:
                nonzero_rows = batch_result[nonzero_mask]
                print(f"    前3个非零行:")
                for i in range(min(3, len(nonzero_rows))):
                    row = nonzero_rows[i]
                    print(f"      [{i}] cls={row[0].item():.0f}, bbox=[{row[1]:.1f}, {row[2]:.1f}, {row[3]:.1f}, {row[4]:.1f}]")
            else:
                print(f"    ⚠️  所有行都是0！")
                # 打印原始数据的前几行
                print(f"    原始result前3行:")
                for i in range(min(3, len(batch_result))):
                    row = batch_result[i]
                    print(f"      [{i}] {row.tolist()}")
        
        print(f"{'='*80}\n")
    
    return result

# 替换preprocess函数
loss_module.v8DetectionLoss.preprocess = debug_preprocess

# 运行训练
if __name__ == '__main__':
    from ultralytics import YOLO
    
    print("="*80)
    print("🔍 诊断v8DetectionLoss.preprocess")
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
            name='diagnose_preprocess_v2',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("💡 诊断完成")
    print("="*80)

