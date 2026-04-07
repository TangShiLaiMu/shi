"""
训练标准YOLOv8n作为baseline
用于对比EdgeAware的性能
"""
from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 训练标准YOLOv8n baseline")
    print("=" * 80)
    
    # 创建模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n-standard.yaml')
    
    # 训练参数
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=10,  # 先训练10个epoch对比
        batch=16,
        imgsz=640,
        device=0,
        workers=8,
        project='runs/train',
        name='yolov8n_baseline',
        exist_ok=False,
        
        # 优化器
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        
        # 损失权重（与EdgeAware一致）
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 数据增强（与EdgeAware一致）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        
        # 验证
        val=True,
        save=True,
        save_period=10,
        plots=True,
        
        # 其他
        verbose=True,
        seed=0,
        deterministic=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)
    
    # 打印最佳结果
    print(f"\n📊 最佳性能:")
    print(f"  mAP50: {results.results_dict.get('metrics/mAP50(B)', 0):.4f}")
    print(f"  mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"  Precision: {results.results_dict.get('metrics/precision(B)', 0):.4f}")
    print(f"  Recall: {results.results_dict.get('metrics/recall(B)', 0):.4f}")

if __name__ == '__main__':
    main()






