#!/usr/bin/env python3
"""
对比EdgeAware和YOLOv8n的训练表现
找出EdgeAware特有的问题
"""
from ultralytics import YOLO
import torch

def train_and_report(model_config, model_name):
    """训练模型并报告关键指标"""
    print("\n" + "="*80)
    print(f"🧪 测试: {model_name}")
    print("="*80)
    
    model = YOLO(model_config)
    
    try:
        print(f"\n训练{model_name}（1个epoch）...")
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name=f'compare_{model_name}',
            verbose=False,
            exist_ok=True,
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print(f"✅ {model_name}训练完成")
        return True
        
    except Exception as e:
        print(f"❌ {model_name}训练失败: {e}")
        return False

if __name__ == '__main__':
    print("="*80)
    print("📊 EdgeAware vs YOLOv8n 对比测试")
    print("="*80)
    print("目标：找出EdgeAware特有的问题（box_loss=0）")
    print()
    
    # 测试YOLOv8n（基线）
    yolov8n_success = train_and_report('yolov8n.yaml', 'YOLOv8n')
    
    # 测试EdgeAware
    edgeaware_success = train_and_report('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', 'EdgeAware')
    
    # 对比结果
    print("\n" + "="*80)
    print("📊 对比结果")
    print("="*80)
    print(f"YOLOv8n:   {'✅ 成功' if yolov8n_success else '❌ 失败'}")
    print(f"EdgeAware: {'✅ 成功' if edgeaware_success else '❌ 失败'}")
    print()
    print("查看详细日志：")
    print("  runs/detect/compare_YOLOv8n/")
    print("  runs/detect/compare_EdgeAware/")
    print()
    print("关键对比指标：")
    print("  - Instances（期望>0）")
    print("  - box_loss（EdgeAware=0是问题，YOLOv8n>4是正常）")
    print("  - cls_loss（都应该下降）")
    print("="*80)

