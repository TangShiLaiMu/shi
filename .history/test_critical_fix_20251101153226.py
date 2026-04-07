#!/usr/bin/env python3
"""
🔥 关键修复验证：gt_(-32.0) + 优化Assigner参数
"""
from ultralytics import YOLO

if __name__ == '__main__':
    print("="*80)
    print("🔥 验证关键修复")
    print("="*80)
    print("修复内容：")
    print("  1. select_candidates_in_gts: gt_(eps) → gt_(-32.0)")
    print("  2. TaskAlignedAssigner: topk=30, alpha=0.25, beta=3.0")
    print("="*80)
    print()
    
    # 使用YOLOv8n进行快速验证
    model = YOLO('yolov8n.yaml')
    model.model.yaml['nc'] = 8
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=3,
            batch=4,
            imgsz=640,
            device=0,
            workers=4,
            name='critical_fix_test',
            verbose=True,
            exist_ok=True,
            
            # 禁用数据增强以加快测试
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print("\n" + "="*80)
        print("✅ 验证完成！")
        print("="*80)
        print("预期结果：")
        print("  Instances应该从1-6提升到100-300")
        print("  box_loss应该>0且开始下降")
        print("  cls_loss应该正常下降")
        print("="*80)
        
    except KeyboardInterrupt:
        print("\n手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


"""
🔥 关键修复验证：gt_(-32.0) + 优化Assigner参数
"""
from ultralytics import YOLO

if __name__ == '__main__':
    print("="*80)
    print("🔥 验证关键修复")
    print("="*80)
    print("修复内容：")
    print("  1. select_candidates_in_gts: gt_(eps) → gt_(-32.0)")
    print("  2. TaskAlignedAssigner: topk=30, alpha=0.25, beta=3.0")
    print("="*80)
    print()
    
    # 使用YOLOv8n进行快速验证
    model = YOLO('yolov8n.yaml')
    model.model.yaml['nc'] = 8
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=3,
            batch=4,
            imgsz=640,
            device=0,
            workers=4,
            name='critical_fix_test',
            verbose=True,
            exist_ok=True,
            
            # 禁用数据增强以加快测试
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print("\n" + "="*80)
        print("✅ 验证完成！")
        print("="*80)
        print("预期结果：")
        print("  Instances应该从1-6提升到100-300")
        print("  box_loss应该>0且开始下降")
        print("  cls_loss应该正常下降")
        print("="*80)
        
    except KeyboardInterrupt:
        print("\n手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

