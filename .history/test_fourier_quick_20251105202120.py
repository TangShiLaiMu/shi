#!/usr/bin/env python3
"""
快速验证傅里叶功能集成
"""
import sys
import os

# 添加路径
if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧪 傅里叶功能快速验证")
print("=" * 80)

try:
    from ultralytics import YOLO
    import torch
    
    # 1. 加载模型
    print("\n✅ 步骤1: 加载模型...")
    model_path = 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
    model = YOLO(model_path)
    print(f"   模型加载成功: {model_path}")
    
    # 2. 检查FTInfer头
    print("\n✅ 步骤2: 检查FTInfer头...")
    has_ftinfer = False
    ftinfer_count = 0
    for i, m in enumerate(model.model.model):
        if m.__class__.__name__ == 'FTInfer':
            has_ftinfer = True
            ftinfer_count += 1
            print(f"   ✅ 层{i}: FTInfer (ft_coef={getattr(m, 'ft_coef', 'N/A')}, "
                  f"ft_length={getattr(m, 'ft_length', 'N/A')})")
    
    if not has_ftinfer:
        print("   ⚠️  未找到FTInfer头")
    
    # 3. 检查损失函数
    print("\n✅ 步骤3: 检查损失函数...")
    try:
        criterion = model.model.init_criterion()
        loss_type = criterion.__class__.__name__
        print(f"   损失类型: {loss_type}")
        
        if 'Fourier' in loss_type:
            print("   ✅ 使用傅里叶损失！")
            if hasattr(criterion, 'ft_coef'):
                print(f"      ft_coef: {criterion.ft_coef}")
                print(f"      ft_length: {criterion.ft_length}")
        elif 'EdgeAware' in loss_type or 'Enhanced' in loss_type:
            print("   ✅ 使用边缘感知损失")
        else:
            print(f"   ⚠️  使用标准损失: {loss_type}")
            if has_ftinfer:
                print("   💡 提示: 有FTInfer头但使用标准损失")
                print("           可能需要修改 DetectionModel.init_criterion()")
    except Exception as e:
        print(f"   ❌ 损失函数初始化失败: {e}")
    
    # 4. 测试前向传播
    print("\n✅ 步骤4: 测试前向传播...")
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        preds = model.model(x)
    
    print(f"   输出数量: {len(preds)}")
    if len(preds) >= 6:
        print("   ✅ 6个或更多输出（Detect + FTInfer）")
        print(f"      前3个 (Detect): {[tuple(p.shape) for p in preds[:3]]}")
        if len(preds) > 3:
            print(f"      后3个 (FTInfer): {[tuple(p.shape) for p in preds[3:6]]}")
    elif len(preds) == 3:
        print("   ⚠️  只有3个输出（仅Detect头）")
    
    # 5. 检查YAML配置
    print("\n✅ 步骤5: 检查YAML配置...")
    yaml_cfg = model.model.yaml
    if 'ft_coef' in yaml_cfg:
        print(f"   ✅ ft_coef: {yaml_cfg['ft_coef']}")
    else:
        print("   ⚠️  YAML中未找到ft_coef参数")
    
    if 'lamda' in yaml_cfg:
        print(f"   ✅ lamda: {yaml_cfg['lamda']}")
    if 'd0' in yaml_cfg:
        print(f"   ✅ d0: {yaml_cfg['d0']}")
    
    # 总结
    print("\n" + "=" * 80)
    print("📊 验证总结")
    print("=" * 80)
    
    status_items = []
    status_items.append(("FTInfer头", "✅ 存在" if has_ftinfer else "❌ 不存在"))
    status_items.append(("损失函数", 
                        f"✅ {loss_type}" if 'Fourier' in loss_type or 'EdgeAware' in loss_type 
                        else f"⚠️ {loss_type}"))
    status_items.append(("输出数量", 
                        "✅ 6个(双头)" if len(preds) >= 6 
                        else f"⚠️ {len(preds)}个"))
    status_items.append(("ft_coef配置", 
                        f"✅ {yaml_cfg.get('ft_coef')}" if 'ft_coef' in yaml_cfg 
                        else "❌ 缺失"))
    
    for item, status in status_items:
        print(f"{item:20s}: {status}")
    
    # 建议
    print("\n" + "=" * 80)
    print("💡 下一步建议")
    print("=" * 80)
    
    if has_ftinfer and 'Fourier' in loss_type and len(preds) >= 6:
        print("✅ 傅里叶功能完全就绪！")
        print("\n立即可以训练:")
        print("   python train_edgeaware_FIXED.py")
        print("   或")
        print("   python -c \"from ultralytics import YOLO; "
              "YOLO('yolov8-EdgeAware.yaml').train(data='safe_vanilla.yaml', epochs=5)\"")
    
    elif has_ftinfer and len(preds) >= 6:
        print("⚠️  FTInfer头存在，但损失函数可能需要修改")
        print("\n修改 ultralytics/nn/tasks.py 中的 init_criterion():")
        print("   添加 FTInfer 检测，使用 EndToEndFourierDetectionLoss")
        print("\n详见: 傅里叶功能_启用指南.md")
    
    else:
        print("❌ 傅里叶功能未完全集成")
        print("\n请检查:")
        print("   1. YAML中是否有FTInfer头")
        print("   2. FTInfer是否正确连接到网络")
        print("\n详见: 傅里叶功能实现检查报告.md")
    
    print("=" * 80)

except ImportError as e:
    print(f"\n❌ 导入失败: {e}")
    print("   请确保在 ultralytics-main 目录下运行")
except Exception as e:
    print(f"\n❌ 验证失败: {e}")
    import traceback
    traceback.print_exc()

