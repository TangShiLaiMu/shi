#!/usr/bin/env python3
"""
删除所有cache文件并重新测试训练
"""
import os
from pathlib import Path

if __name__ == '__main__':
    print("="*80)
    print("🔧 修复cls_loss爆炸问题：删除cache并重新测试")
    print("="*80)
    
    # 删除所有可能的cache文件
    cache_files = [
        'F:/PPE1/calibration_dataset/train/labels.cache',
        'F:/PPE1/calibration_dataset/valid/labels.cache',
        'datasets/labels.cache',
    ]
    
    print("\n步骤1: 删除旧cache文件")
    print("-"*80)
    for cache_path in cache_files:
        if os.path.exists(cache_path):
            try:
                os.remove(cache_path)
                print(f"✅ 已删除: {cache_path}")
            except Exception as e:
                print(f"⚠️  删除失败: {cache_path} - {e}")
        else:
            print(f"⏭️  不存在: {cache_path}")
    
    print("\n" + "="*80)
    print("步骤2: 测试修复（使用标准YOLOv8n）")
    print("="*80)
    print("\n🔧 已修复的BUG:")
    print("  dataset.py L201: np.concatenate维度错误")
    print("  修复前: np.concatenate([lb['cls'], lb['bboxes']], axis=1)")
    print("  修复后: np.concatenate([lb['cls'].reshape(-1, 1), lb['bboxes']], axis=1)")
    print("\n开始训练...")
    print("-"*80)
    
    from ultralytics import YOLO
    
    try:
        # 使用标准YOLOv8n测试
        model = YOLO('yolov8n.yaml')
        
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # Windows兼容
            patience=50,
            verbose=True,
            plots=False,
            val=False
        )
        
        print("\n" + "="*80)
        print("✅ 测试完成！")
        print("="*80)
        print("\n📊 结果分析:")
        print("  如果cls_loss < 10: ✅ BUG已修复！")
        print("  如果cls_loss仍 > 1000: ❌ 仍有其他问题")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


"""
删除所有cache文件并重新测试训练
"""
import os
from pathlib import Path

if __name__ == '__main__':
    print("="*80)
    print("🔧 修复cls_loss爆炸问题：删除cache并重新测试")
    print("="*80)
    
    # 删除所有可能的cache文件
    cache_files = [
        'F:/PPE1/calibration_dataset/train/labels.cache',
        'F:/PPE1/calibration_dataset/valid/labels.cache',
        'datasets/labels.cache',
    ]
    
    print("\n步骤1: 删除旧cache文件")
    print("-"*80)
    for cache_path in cache_files:
        if os.path.exists(cache_path):
            try:
                os.remove(cache_path)
                print(f"✅ 已删除: {cache_path}")
            except Exception as e:
                print(f"⚠️  删除失败: {cache_path} - {e}")
        else:
            print(f"⏭️  不存在: {cache_path}")
    
    print("\n" + "="*80)
    print("步骤2: 测试修复（使用标准YOLOv8n）")
    print("="*80)
    print("\n🔧 已修复的BUG:")
    print("  dataset.py L201: np.concatenate维度错误")
    print("  修复前: np.concatenate([lb['cls'], lb['bboxes']], axis=1)")
    print("  修复后: np.concatenate([lb['cls'].reshape(-1, 1), lb['bboxes']], axis=1)")
    print("\n开始训练...")
    print("-"*80)
    
    from ultralytics import YOLO
    
    try:
        # 使用标准YOLOv8n测试
        model = YOLO('yolov8n.yaml')
        
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # Windows兼容
            patience=50,
            verbose=True,
            plots=False,
            val=False
        )
        
        print("\n" + "="*80)
        print("✅ 测试完成！")
        print("="*80)
        print("\n📊 结果分析:")
        print("  如果cls_loss < 10: ✅ BUG已修复！")
        print("  如果cls_loss仍 > 1000: ❌ 仍有其他问题")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

