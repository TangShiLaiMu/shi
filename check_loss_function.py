"""
详细检查loss函数和检测头配置
"""
import torch
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

print("=" * 80)
print("🔍 Loss函数和检测头诊断")
print("=" * 80)

# 加载模型
model = YOLO("ultralytics/cfg/models/v8/yolov8-CBAM.yaml")

print("\n1️⃣ 检测头配置")
print("=" * 80)
detect_head = model.model.model[-1]
print(f"检测头类型: {detect_head.__class__.__name__}")
print(f"类别数 (nc): {detect_head.nc}")
print(f"Stride: {detect_head.stride}")
print(f"reg_max: {detect_head.reg_max}")

print("\n2️⃣ Loss函数初始化")
print("=" * 80)
try:
    loss_fn = v8DetectionLoss(model.model)
    print(f"✓ Loss函数创建成功")
    
    print("\n3️⃣ TaskAlignedAssigner参数")
    print("=" * 80)
    print(f"topk: {loss_fn.assigner.topk}")
    print(f"alpha: {loss_fn.assigner.alpha}")
    print(f"beta: {loss_fn.assigner.beta}")
    print(f"num_classes: {loss_fn.assigner.num_classes}")
    print(f"eps: {loss_fn.assigner.eps}")
    
    print("\n4️⃣ Loss超参数 (hyp)")
    print("=" * 80)
    print(f"box gain: {loss_fn.hyp.box}")
    print(f"cls gain: {loss_fn.hyp.cls}")
    print(f"dfl gain: {loss_fn.hyp.dfl}")
    
    print("\n5️⃣ 其他Loss配置")
    print("=" * 80)
    print(f"use_dfl: {loss_fn.use_dfl}")
    print(f"nc (类别数): {loss_fn.nc}")
    print(f"device: {loss_fn.device}")
    
    print("\n" + "=" * 80)
    print("📊 诊断结果")
    print("=" * 80)
    
    issues = []
    
    # 检查topk和beta
    if loss_fn.assigner.topk != 20:
        issues.append(f"⚠️ topk={loss_fn.assigner.topk}, 期望20")
    else:
        print(f"✓ topk正确: {loss_fn.assigner.topk}")
    
    if loss_fn.assigner.beta != 2.5:
        issues.append(f"⚠️ beta={loss_fn.assigner.beta}, 期望2.5")
    else:
        print(f"✓ beta正确: {loss_fn.assigner.beta}")
    
    # 检查cls gain（可能是cls_loss高的原因）
    if loss_fn.hyp.cls != 0.5:
        issues.append(f"⚠️ cls gain={loss_fn.hyp.cls}, 标准值是0.5")
    else:
        print(f"✓ cls gain正确: {loss_fn.hyp.cls}")
    
    # 检查类别数
    if loss_fn.nc != 8:
        issues.append(f"🔴 类别数不匹配: loss_fn.nc={loss_fn.nc}, 应该是8")
    else:
        print(f"✓ 类别数正确: {loss_fn.nc}")
    
    if issues:
        print("\n发现的问题:")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\n✅ 所有配置正确！")
    
    # 模拟一个batch计算loss
    print("\n" + "=" * 80)
    print("6️⃣ 测试loss计算")
    print("=" * 80)
    
    batch_size = 2
    # 模拟检测头输出
    feats = []
    for i, stride in enumerate(detect_head.stride):
        h, w = 640 // stride, 640 // stride
        feat = torch.randn(batch_size, loss_fn.no, h, w, device=loss_fn.device)
        feats.append(feat)
    
    # 模拟ground truth
    batch = {
        'batch_idx': torch.tensor([0, 0, 1], device=loss_fn.device),
        'cls': torch.tensor([[0], [1], [2]], device=loss_fn.device),
        'bboxes': torch.tensor([
            [0.3, 0.3, 0.1, 0.1],
            [0.5, 0.5, 0.2, 0.2],
            [0.7, 0.7, 0.15, 0.15]
        ], device=loss_fn.device)
    }
    
    try:
        total_loss, loss_items = loss_fn(feats, batch)
        print(f"✓ Loss计算成功")
        print(f"  Total loss: {total_loss.item():.4f}")
        print(f"  box_loss: {loss_items[0].item():.4f}")
        print(f"  cls_loss: {loss_items[1].item():.4f}")
        print(f"  dfl_loss: {loss_items[2].item():.4f}")
        
        # 检查cls_loss是否异常
        if loss_items[1].item() > 100:
            print(f"\n⚠️ cls_loss异常高: {loss_items[1].item():.2f}")
            print(f"  可能原因:")
            print(f"    1. 检测头输出的logits值过大")
            print(f"    2. BCE loss计算有问题")
            print(f"    3. target_scores计算有问题")
    except Exception as e:
        print(f"❌ Loss计算失败: {e}")
        import traceback
        traceback.print_exc()
        
except Exception as e:
    print(f"❌ 创建loss函数失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("✓ 诊断完成")
print("=" * 80)

