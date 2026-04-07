#!/usr/bin/env python3
"""快速检查当前参数"""
import sys

print("="*80)
print("🔍 快速参数检查")
print("="*80)

# 1. 检查 TaskAlignedAssigner
try:
    from ultralytics.utils.tal import TaskAlignedAssigner
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics import YOLO
    
    # 创建模型
    model = YOLO('yolov8n.yaml')
    loss_fn = v8DetectionLoss(model.model)
    
    print("\n1️⃣  TaskAlignedAssigner 参数:")
    print(f"   topk:  {loss_fn.assigner.topk}  {'✅' if loss_fn.assigner.topk == 10 else '❌ 应该是10'}")
    print(f"   alpha: {loss_fn.assigner.alpha} {'✅' if loss_fn.assigner.alpha == 0.5 else '❌ 应该是0.5'}")
    print(f"   beta:  {loss_fn.assigner.beta}  {'✅' if loss_fn.assigner.beta == 6.0 else '❌ 应该是6.0'}")
    
    # 2. 检查 IoU 计算
    print("\n2️⃣  IoU 计算方式:")
    import inspect
    source = inspect.getsource(TaskAlignedAssigner.iou_calculation)
    if 'CIoU=True' in source:
        print("   ✅ 使用 CIoU")
    elif 'EIoU=True' in source:
        print("   ❌ 使用 EIoU (应该改为 CIoU)")
    else:
        print("   ⚠️  未明确指定")
    
    # 3. 检查 ultralytics 包路径
    print("\n3️⃣  ultralytics 包路径:")
    import ultralytics
    print(f"   {ultralytics.__file__}")
    if '/site-packages/' in ultralytics.__file__:
        print("   ❌ 使用的是 pip 安装的版本，不是本地版本！")
        print("   💡 需要运行: pip uninstall ultralytics -y && pip install -e .")
    else:
        print("   ✅ 使用本地版本")
    
    # 4. 检查 loss.py 中的6输出逻辑
    print("\n4️⃣  检查 loss.py 中的双头逻辑:")
    with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
        content = f.read()
        if 'len(feats) == 6' in content and 'feats = feats[:3]' in content:
            print("   ⚠️  发现6输出截断逻辑（可能影响训练）")
            # 检查是否有条件判断
            if 'detect_modules' in content or 'FTInfer' in content:
                print("      （但有条件检查，应该不影响标准模型）")
        else:
            print("   ✅ 未发现无条件截断")
    
    print("\n" + "="*80)
    
    # 判断是否需要重新安装
    if (loss_fn.assigner.topk != 10 or 
        loss_fn.assigner.beta != 6.0 or 
        '/site-packages/' in ultralytics.__file__):
        print("❌ 参数未生效！需要执行:")
        print("   pip uninstall ultralytics -y")
        print("   pip install -e .")
        sys.exit(1)
    else:
        print("✅ 所有参数已正确配置")
        sys.exit(0)
        
except Exception as e:
    print(f"\n❌ 检查失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)





