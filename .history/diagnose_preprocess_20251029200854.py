#!/usr/bin/env python3
"""
诊断preprocess函数：找出为什么gt_bboxes变成全0
"""
import torch
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

debug_count = 0

def patch_preprocess():
    """注入调试代码到preprocess"""
    original_preprocess = loss_module.v8DetectionLoss.preprocess
    
    def debug_preprocess(self, targets, batch_size, scale_tensor):
        global debug_count
        
        if debug_count < 3:
            debug_count += 1
            print(f"\n{'='*80}")
            print(f"[Preprocess Debug #{debug_count}]")
            print(f"{'='*80}")
            print(f"📥 输入:")
            print(f"  targets shape: {targets.shape}")
            print(f"  batch_size: {batch_size}")
            print(f"  scale_tensor: {scale_tensor}")
            
            # 检查输入targets
            if len(targets) > 0:
                print(f"\n  前5个targets:")
                for i in range(min(5, len(targets))):
                    t = targets[i]
                    print(f"    [{i}] batch_idx={t[0]:.0f}, cls={t[1]:.0f}, bbox=[{t[2]:.3f}, {t[3]:.3f}, {t[4]:.3f}, {t[5]:.3f}]")
            else:
                print(f"  ⚠️  targets为空！")
        
        # 调用原始函数
        result = original_preprocess(self, targets, batch_size, scale_tensor)
        
        if debug_count <= 3:
            print(f"\n📤 输出:")
            print(f"  result shape: {result.shape}")
            
            # 检查输出
            for b in range(min(batch_size, 2)):  # 只检查前2个batch
                batch_result = result[b]
                valid_mask = batch_result[:, 1:5].sum(1) > 0
                valid_count = valid_mask.sum().item()
                
                print(f"\n  Batch {b}:")
                print(f"    有效GT数量: {valid_count}")
                
                if valid_count > 0:
                    valid_gt = batch_result[valid_mask]
                    print(f"    前3个有效GT:")
                    for i in range(min(3, len(valid_gt))):
                        gt = valid_gt[i]
                        print(f"      [{i}] cls={gt[0]:.0f}, bbox=[{gt[1]:.1f}, {gt[2]:.1f}, {gt[3]:.1f}, {gt[4]:.1f}]")
                else:
                    print(f"    ⚠️  没有有效GT！所有bbox都是0！")
            
            print(f"{'='*80}\n")
        
        return result
    
    loss_module.v8DetectionLoss.preprocess = debug_preprocess
    print("✅ preprocess调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🔬 诊断preprocess函数")
    print("="*80)
    
    patch_preprocess()
    
    print("\n加载EdgeAware模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    try:
        print("\n开始训练...")
        print("-"*80)
        
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='diagnose_preprocess',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print("-"*80)
        print("\n✅ 训练完成")
        
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("📊 诊断结论")
    print("="*80)
    print("关键检查：")
    print("  1. 输入targets中的bbox坐标是否正常（归一化[0,1]范围）")
    print("  2. scale_tensor的值是否合理（应该是[640, 640, 640, 640]）")
    print("  3. 输出result中是否有有效的GT bbox")
    print("  4. 如果输出全是0，说明preprocess函数有bug")
    print("="*80)

