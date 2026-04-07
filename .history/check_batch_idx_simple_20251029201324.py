#!/usr/bin/env python3
"""
简单检查：在loss计算前查看batch_idx
"""
from ultralytics import YOLO

batch_count = 0

def check_batch_hook(trainer):
    """Hook到trainer的预处理步骤"""
    global batch_count
    original_preprocess = trainer.preprocess_batch
    
    def debug_preprocess(batch):
        global batch_count
        batch_count += 1
        
        if batch_count <= 3:
            print(f"\n{'='*80}")
            print(f"[检查 Batch #{batch_count}]")
            print(f"{'='*80}")
            print(f"📊 Batch内容:")
            print(f"  img shape: {batch['img'].shape}")
            print(f"  batch_idx shape: {batch['batch_idx'].shape}")
            print(f"  batch_idx values: {batch['batch_idx'].tolist()[:20]}")  # 前20个
            print(f"  batch_idx unique: {batch['batch_idx'].unique().tolist()}")
            print(f"  cls shape: {batch['cls'].shape}")
            print(f"  bboxes shape: {batch['bboxes'].shape}")
            
            if len(batch['bboxes']) > 0:
                print(f"\n📦 前5个targets:")
                for i in range(min(5, len(batch['batch_idx']))):
                    bid = batch['batch_idx'][i].item()
                    cls = batch['cls'][i].item()
                    bbox = batch['bboxes'][i]
                    print(f"  [{i}] batch_idx={bid:.0f}, cls={cls:.0f}, bbox=[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]")
                
                print(f"\n📊 每个batch_id的目标数:")
                for j in range(4):
                    count = (batch['batch_idx'] == j).sum().item()
                    print(f"  batch_id={j}: {count} 个目标")
                    if count == 0:
                        print(f"    ⚠️  batch_id={j} 没有目标！")
            
            print(f"{'='*80}\n")
        
        return original_preprocess(batch)
    
    trainer.preprocess_batch = debug_preprocess

if __name__ == '__main__':
    print("="*80)
    print("🔍 检查dataloader的batch_idx")
    print("="*80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    # Hook到trainer
    from ultralytics.engine import trainer as trainer_module
    original_setup_model = trainer_module.BaseTrainer.setup_model
    
    def hooked_setup_model(self):
        result = original_setup_model(self)
        check_batch_hook(self)
        return result
    
    trainer_module.BaseTrainer.setup_model = hooked_setup_model
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='check_batch_idx',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
    except KeyboardInterrupt:
        print("\n手动中断")
    except Exception as e:
        print(f"\n错误: {e}")
    
    print("\n" + "="*80)
    print("💡 诊断结论:")
    print("  - 如果batch_idx包含0,1,2,3 → batch_idx正常")
    print("  - 如果batch_idx缺失某些值 → 这就是bug！preprocess会把对应batch填充为0")
    print("  - 如果bbox坐标不在[0,1]范围 → 数据加载有问题")
    print("="*80)

