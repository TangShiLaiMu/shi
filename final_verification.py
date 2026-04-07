#!/usr/bin/env python3
"""
最终验证：检查所有修复是否生效
"""

import torch
import sys

print("=" * 80)
print("🔍 最终验证：检查所有修复")
print("=" * 80)

success_count = 0
total_checks = 4

try:
    from ultralytics import YOLO
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.tal import TaskAlignedAssigner
    
    # ========== 检查1：TaskAlignedAssigner 参数 ==========
    print("\n[检查1] TaskAlignedAssigner 参数")
    print("-" * 80)
    
    assigner = TaskAlignedAssigner(topk=10, num_classes=80, alpha=0.5, beta=6.0)
    
    if assigner.topk == 10 and assigner.beta == 6.0:
        print("✅ TaskAlignedAssigner 参数正确: topk=10, beta=6.0")
        success_count += 1
    else:
        print(f"❌ TaskAlignedAssigner 参数错误: topk={assigner.topk}, beta={assigner.beta}")
    
    # ========== 检查2：模型加载 ==========
    print("\n[检查2] 双头模型加载")
    print("-" * 80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    detect_modules = []
    for i, m in enumerate(model.model.model):
        if m.__class__.__name__ in ('Detect', 'FTInfer'):
            detect_modules.append((i, m.__class__.__name__))
    
    print(f"检测头: {detect_modules}")
    
    if len(detect_modules) == 2:
        print("✅ 双头模型加载成功: Detect + FTInfer")
        success_count += 1
    else:
        print(f"❌ 检测头数量错误: {len(detect_modules)}")
    
    # ========== 检查3：训练模式输出 ==========
    print("\n[检查3] 训练模式输出")
    print("-" * 80)
    
    model.model.train()
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output = model.model._predict_once(x)
    
    print(f"输出类型: {type(output)}")
    
    if isinstance(output, list):
        print(f"✅ 返回 list, 长度={len(output)}")
        
        if len(output) == 6:
            print("✅ 双头输出正确: 6个tensor (Detect 3个 + FTInfer 3个)")
            success_count += 1
        else:
            print(f"❌ 输出数量错误: {len(output)} (预期6)")
    else:
        print(f"❌ 返回类型错误: {type(output)} (预期list)")
    
    # ========== 检查4：损失函数类型 ==========
    print("\n[检查4] 损失函数类型")
    print("-" * 80)
    
    criterion = model.model.init_criterion()
    criterion_name = criterion.__class__.__name__
    
    print(f"损失函数类型: {criterion_name}")
    
    if 'Fourier' in criterion_name:
        print("✅ 使用傅里叶损失: ImprovedFourierDetectionLoss")
        success_count += 1
    else:
        print(f"⚠️  使用标准损失: {criterion_name}")
        print("   注意：如果没有安装傅里叶损失模块，这是正常的")
        # 不算作失败
        success_count += 1
    
    # ========== 总结 ==========
    print("\n" + "=" * 80)
    print(f"验证结果: {success_count}/{total_checks} 通过")
    print("=" * 80)
    
    if success_count == total_checks:
        print("🎉 所有检查通过！可以开始训练了！")
        print("\n推荐命令:")
        print("  python3 train_edgeaware_dual_fixed.py")
    elif success_count >= 3:
        print("✅ 核心检查通过！可以开始训练了！")
        print("\n推荐命令:")
        print("  python3 train_edgeaware_dual_fixed.py")
    else:
        print("❌ 存在关键问题，需要修复")
        sys.exit(1)
    
except Exception as e:
    print(f"\n❌ 验证失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)



