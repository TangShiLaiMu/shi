"""
检查TaskAlignedAssigner参数是否正确应用
"""
from ultralytics import YOLO
import torch

print("=" * 80)
print("🔍 检查TaskAlignedAssigner参数")
print("=" * 80)

# 加载模型
model = YOLO("yolov8n.yaml")

# 创建一个虚拟batch用于初始化loss
from ultralytics.utils.loss import v8DetectionLoss

# 获取model.model（内部模型）
try:
    # 初始化loss
    loss_fn = v8DetectionLoss(model.model)
    
    print("\n✓ Loss函数已初始化")
    print("\nTaskAlignedAssigner参数:")
    print(f"  topk: {loss_fn.assigner.topk}")
    print(f"  alpha: {loss_fn.assigner.alpha}")
    print(f"  beta: {loss_fn.assigner.beta}")
    print(f"  num_classes: {loss_fn.assigner.nc}")
    
    print("\n" + "=" * 80)
    print("预期参数:")
    print("=" * 80)
    print("  topk: 20")
    print("  alpha: 0.5")
    print("  beta: 2.5")
    
    print("\n" + "=" * 80)
    print("判断:")
    print("=" * 80)
    
    if loss_fn.assigner.topk == 20 and loss_fn.assigner.beta == 2.5:
        print("  ✅ 参数正确！新配置已生效")
    elif loss_fn.assigner.topk == 13 and loss_fn.assigner.beta == 4.0:
        print("  ⚠️  参数仍是旧值（topk=13, beta=4.0）")
        print("  可能原因：缓存或模块未重新加载")
    elif loss_fn.assigner.topk == 10 and loss_fn.assigner.beta == 6.0:
        print("  🔴 参数是YOLOv8默认值（topk=10, beta=6.0）")
        print("  问题：修改未生效！")
    else:
        print(f"  ❓ 未知参数组合: topk={loss_fn.assigner.topk}, beta={loss_fn.assigner.beta}")
    
except Exception as e:
    print(f"\n❌ 检查失败: {e}")
    import traceback
    traceback.print_exc()

