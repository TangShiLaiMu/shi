#!/usr/bin/env python3
"""
同时测试训练模式和推理模式的输出
"""

import torch
import sys

print("=" * 80)
print("🔍 双模式输出诊断")
print("=" * 80)

try:
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    print("✅ 模型加载成功\n")
    
    # 检查检测头
    detect_modules = []
    for i, m in enumerate(model.model.model):
        if m.__class__.__name__ in ('Detect', 'FTInfer'):
            detect_modules.append((i, m.__class__.__name__))
    
    print(f"检测头: {detect_modules}")
    print(f"检测头数量: {len(detect_modules)}\n")
    
    x = torch.randn(1, 3, 640, 640)
    
    # ========== 测试1：训练模式 ==========
    print("=" * 80)
    print("测试1：训练模式 (model.train())")
    print("=" * 80)
    
    model.model.train()
    print(f"模型训练状态: {model.model.training}")
    
    with torch.no_grad():
        output_train = model.model._predict_once(x)
    
    print(f"\n输出类型: {type(output_train)}")
    
    if isinstance(output_train, list):
        print(f"✅ 返回 list")
        print(f"   长度: {len(output_train)}")
        for i, o in enumerate(output_train[:6]):
            if isinstance(o, torch.Tensor):
                print(f"   [{i}]: Tensor, shape={o.shape}")
    elif isinstance(output_train, tuple):
        print(f"❌ 返回 tuple（不应该在训练模式下）")
        print(f"   长度: {len(output_train)}")
        for i, o in enumerate(output_train):
            if isinstance(o, list):
                print(f"   [{i}]: list, len={len(o)}")
            elif isinstance(o, torch.Tensor):
                print(f"   [{i}]: Tensor, shape={o.shape}")
    else:
        print(f"❌ 未知类型: {type(output_train)}")
    
    # ========== 测试2：推理模式 ==========
    print("\n" + "=" * 80)
    print("测试2：推理模式 (model.eval())")
    print("=" * 80)
    
    model.model.eval()
    print(f"模型训练状态: {model.model.training}")
    
    with torch.no_grad():
        output_eval = model.model._predict_once(x)
    
    print(f"\n输出类型: {type(output_eval)}")
    
    if isinstance(output_eval, list):
        print(f"✅ 返回 list")
        print(f"   长度: {len(output_eval)}")
        for i, o in enumerate(output_eval[:6]):
            if isinstance(o, torch.Tensor):
                print(f"   [{i}]: Tensor, shape={o.shape}")
    elif isinstance(output_eval, tuple):
        print(f"⚠️  返回 tuple（推理模式预期）")
        print(f"   长度: {len(output_eval)}")
        for i, o in enumerate(output_eval):
            if isinstance(o, list):
                print(f"   [{i}]: list, len={len(o)}")
                for j, oo in enumerate(o[:3]):
                    if isinstance(oo, torch.Tensor):
                        print(f"      [{j}]: Tensor, shape={oo.shape}")
            elif isinstance(o, torch.Tensor):
                print(f"   [{i}]: Tensor, shape={o.shape}")
    else:
        print(f"❌ 未知类型: {type(output_eval)}")
    
    # ========== 总结 ==========
    print("\n" + "=" * 80)
    print("诊断结果")
    print("=" * 80)
    
    train_ok = isinstance(output_train, list) and len(output_train) == 6
    eval_ok = isinstance(output_eval, (list, tuple))
    
    if train_ok:
        print("✅ 训练模式输出正确：list, 6个tensor")
    else:
        print(f"❌ 训练模式输出错误：{type(output_train)}, "
              f"len={len(output_train) if isinstance(output_train, (list, tuple)) else 'N/A'}")
        print("   预期：list, 6个tensor")
        print("   原因：_predict_once 没有正确收集双头输出")
    
    if isinstance(output_eval, list) and len(output_eval) == 6:
        print("✅ 推理模式输出正确：已处理tuple，返回list, 6个tensor")
    elif isinstance(output_eval, tuple):
        print("⚠️  推理模式返回tuple：需要在 _predict_once 中处理")
        print("   说明：tuple处理代码未生效")
    else:
        print(f"❌ 推理模式输出异常：{type(output_eval)}")
    
    print("\n" + "=" * 80)
    if train_ok:
        print("🎉 修复成功！可以开始训练了")
    else:
        print("⚠️  需要修复 _predict_once")
        print("   执行：python3 force_fix_tasks.py")
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 诊断失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)



