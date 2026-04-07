"""
全面诊断傅里叶功能是否真的在工作
检查：
1. FTInfer前向传播是否生成预测
2. 傅里叶损失是否被计算
3. 傅里叶损失是否被添加到总损失
4. FTInfer参数是否有梯度
5. FTInfer参数是否被更新
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils import LOGGER
import sys

def diagnose_fourier():
    print("="*80)
    print(" 傅里叶功能全面诊断")
    print("="*80)
    
    # 1. 加载模型
    print("\n📋 [步骤1] 加载模型...")
    try:
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-DualHead.yaml")
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 2. 检查模型结构
    print("\n📋 [步骤2] 检查模型结构...")
    detect_head = None
    ftinfer_head = None
    
    for i, m in enumerate(model.model.model):
        if m.__class__.__name__ == 'Detect':
            detect_head = (i, m)
            print(f"   ✅ 找到 Detect 头 (层{i})")
            print(f"      - stride: {m.stride}")
            print(f"      - nc: {m.nc}")
        elif m.__class__.__name__ == 'FTInfer':
            ftinfer_head = (i, m)
            print(f"   ✅ 找到 FTInfer 头 (层{i})")
            print(f"      - stride: {m.stride}")
            print(f"      - ft_coef: {m.ft_coef}")
            print(f"      - na: {m.na}")
    
    if not detect_head:
        print("   ❌ 没有找到 Detect 头！")
        return
    
    if not ftinfer_head:
        print("   ❌ 没有找到 FTInfer 头！")
        print("   🔴 这是问题根源：傅里叶功能未被使用！")
        return
    
    # 3. 检查前向传播
    print("\n📋 [步骤3] 测试前向传播...")
    model.model.train()  # 设置为训练模式
    
    # 创建虚拟输入
    dummy_input = torch.randn(2, 3, 640, 640)  # [batch, channels, height, width]
    
    try:
        with torch.no_grad():
            outputs = model.model(dummy_input)
        
        print(f"   ✅ 前向传播成功")
        print(f"   - 输出数量: {len(outputs)}")
        
        if len(outputs) == 6:
            print(f"   ✅ 双检测头输出正确 (Detect: 3个尺度 + FTInfer: 3个尺度)")
            for i, out in enumerate(outputs):
                print(f"      - 输出{i}: shape={out.shape}")
        else:
            print(f"   ⚠️  输出数量异常: {len(outputs)} (期望: 6)")
            for i, out in enumerate(outputs):
                print(f"      - 输出{i}: shape={out.shape}")
    except Exception as e:
        print(f"   ❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 4. 检查 FTInfer 参数
    print("\n📋 [步骤4] 检查 FTInfer 参数...")
    ftinfer_idx, ftinfer = ftinfer_head
    
    total_params = 0
    for name, param in ftinfer.named_parameters():
        total_params += param.numel()
    
    print(f"   ✅ FTInfer 参数数量: {total_params:,}")
    print(f"   - 参数示例 (前5个):")
    for i, (name, param) in enumerate(ftinfer.named_parameters()):
        if i < 5:
            print(f"      {name}: shape={param.shape}, mean={param.mean().item():.6f}")
    
    # 5. 检查损失函数
    print("\n📋 [步骤5] 检查损失函数...")
    
    # 初始化损失函数
    try:
        criterion = model.model.init_criterion()
        print(f"   ✅ 损失函数类型: {criterion.__class__.__name__}")
        
        if 'Fourier' in criterion.__class__.__name__:
            print(f"   ✅ 使用傅里叶损失函数")
            print(f"      - ft_xy_weight: {criterion.ft_xy_weight}")
            print(f"      - ft_coef_weight: {criterion.ft_coef_weight}")
            print(f"      - n_loop: {criterion.n_loop}")
            print(f"      - use_gradient_stop: {criterion.use_gradient_stop}")
        else:
            print(f"   ⚠️  使用标准损失函数，未启用傅里叶损失")
            print(f"   🔴 这可能是问题原因：需要使用 ImprovedFourierDetectionLoss")
    except Exception as e:
        print(f"   ❌ 损失函数初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 6. 模拟一个训练步骤
    print("\n📋 [步骤6] 模拟训练步骤...")
    
    # 创建虚拟批次数据
    # 格式：batch中有2张图，每张图1个目标，共2个目标
    batch = {
        'img': torch.randn(2, 3, 640, 640),
        'cls': torch.tensor([[0], [1]], dtype=torch.long),  # [2, 1]
        'bboxes': torch.tensor([
            [100, 100, 200, 200],   # 第1个目标 (归一化前的像素坐标)
            [150, 150, 250, 250]    # 第2个目标
        ], dtype=torch.float32) / 640.0,  # [2, 4]，归一化到0-1
        'batch_idx': torch.tensor([0, 1], dtype=torch.long),  # [2]
    }
    
    # 如果有傅里叶损失，需要添加傅里叶目标
    if 'Fourier' in criterion.__class__.__name__:
        # 生成虚拟傅里叶目标
        ft_coef = ftinfer.ft_coef
        ft_length = 2 + 4 * ft_coef
        
        fourier_targets = torch.randn(2, ft_length)  # [num_objects, ft_length]
        batch['fourier_targets'] = fourier_targets
        print(f"   ✅ 添加傅里叶目标: shape={fourier_targets.shape}")
    
    try:
        model.model.train()
        
        # 记录参数初始值
        ftinfer_param_before = None
        for param in ftinfer.parameters():
            ftinfer_param_before = param.clone().detach()
            break
        
        # 前向传播
        preds = model.model(batch['img'])
        print(f"   ✅ 前向传播: 输出数量={len(preds)}")
        
        # 计算损失
        loss, loss_items = criterion(preds, batch)
        print(f"   ✅ 损失计算成功")
        print(f"      - 总损失: {loss.item():.6f}")
        print(f"      - 损失项: box={loss_items[0]:.4f}, cls={loss_items[1]:.4f}, dfl={loss_items[2]:.4f}")
        
        # 反向传播
        loss.backward()
        print(f"   ✅ 反向传播成功")
        
        # 检查 FTInfer 是否有梯度
        has_grad = False
        grad_norm = 0.0
        for name, param in ftinfer.named_parameters():
            if param.grad is not None:
                has_grad = True
                grad_norm += param.grad.norm().item()
        
        if has_grad:
            print(f"   ✅ FTInfer 参数有梯度")
            print(f"      - 梯度范数: {grad_norm:.6f}")
        else:
            print(f"   ❌ FTInfer 参数没有梯度！")
            print(f"   🔴 这是问题根源：傅里叶分支没有梯度流动！")
        
        # 模拟优化器更新
        optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
        optimizer.step()
        
        # 检查参数是否更新
        ftinfer_param_after = None
        for param in ftinfer.parameters():
            ftinfer_param_after = param.clone().detach()
            break
        
        if ftinfer_param_before is not None and ftinfer_param_after is not None:
            param_diff = (ftinfer_param_after - ftinfer_param_before).abs().mean().item()
            print(f"   ✅ 参数更新检查")
            print(f"      - 参数变化: {param_diff:.8f}")
            
            if param_diff > 1e-10:
                print(f"   ✅ FTInfer 参数被更新")
            else:
                print(f"   ⚠️  FTInfer 参数几乎没有变化")
                print(f"   🔴 可能问题：梯度太小或被梯度停止阻断")
        
    except Exception as e:
        print(f"   ❌ 训练步骤失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 7. 总结
    print("\n" + "="*80)
    print(" 诊断总结")
    print("="*80)
    
    if not ftinfer_head:
        print("🔴 关键问题：FTInfer 头不存在")
        print("   → 解决方案：检查模型配置文件和 FTInfer 类导入")
    elif not has_grad:
        print("🔴 关键问题：FTInfer 没有梯度")
        print("   → 可能原因1：损失函数未计算傅里叶损失")
        print("   → 可能原因2：梯度停止阻断了梯度流动")
        print("   → 可能原因3：傅里叶损失权重太小")
    elif param_diff < 1e-10:
        print("🟡 潜在问题：FTInfer 参数更新太小")
        print("   → 可能原因：傅里叶损失权重太小或梯度太小")
    else:
        print("✅ 傅里叶功能正常工作")
        print("   - FTInfer 头存在并正确初始化")
        print("   - 前向传播正常")
        print("   - 损失计算正常")
        print("   - 梯度流动正常")
        print("   - 参数更新正常")
    
    print("="*80)

if __name__ == "__main__":
    diagnose_fourier()

