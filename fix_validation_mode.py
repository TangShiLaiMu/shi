"""
临时修复：验证时使用训练模式
避免BatchNorm running stats导致的崩溃
"""
import torch
from ultralytics import YOLO

def validate_with_train_mode(model_path, data_yaml):
    """
    使用训练模式进行验证
    这样BatchNorm会使用当前batch的统计量，而不是running stats
    """
    print("=" * 80)
    print("🔧 使用训练模式进行验证")
    print("=" * 80)
    
    # 加载模型
    model = YOLO(model_path)
    
    # 关键：设置为训练模式，但不计算梯度
    model.model.train()
    
    # 验证
    with torch.no_grad():
        results = model.val(
            data=data_yaml,
            batch=32,
            device=0,
            plots=False,
            verbose=True
        )
    
    print("\n" + "=" * 80)
    print("✅ 验证完成")
    print("=" * 80)
    print(f"\n📊 性能指标（训练模式验证）:")
    print(f"  Precision: {results.results_dict.get('metrics/precision(B)', 0):.4f}")
    print(f"  Recall:    {results.results_dict.get('metrics/recall(B)', 0):.4f}")
    print(f"  mAP50:     {results.results_dict.get('metrics/mAP50(B)', 0):.4f}")
    print(f"  mAP50-95:  {results.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")
    
    return results

if __name__ == '__main__':
    # 使用当前训练的最佳权重
    results = validate_with_train_mode(
        model_path='runs/detect/edgeaware_fixed/weights/best.pt',
        data_yaml='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'
    )






