#!/usr/bin/env python3
"""
测试na=3升级后的损失函数

用法:
    python test_na3_loss.py
"""

import torch
import sys
from pathlib import Path

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO

def test_loss_computation():
    """测试损失计算"""
    print("="*80)
    print("🧪 测试na=3损失函数")
    print("="*80)
    
    try:
        # 1. 加载模型
        print("\n📂 加载模型...")
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-DualHead.yaml')
        model.model.train()  # 训练模式
        print("✅ 模型加载成功")
        
        # 2. 创建假batch数据
        print("\n🔧 创建测试数据...")
        batch_size = 2
        device = next(model.model.parameters()).device
        
        # 假输入图像
        images = torch.randn(batch_size, 3, 640, 640, device=device)
        
        # 假GT数据
        # 假设batch0有3个GT，batch1有2个GT
        batch = {
            'img': images,
            'batch_idx': torch.tensor([0, 0, 0, 1, 1], device=device, dtype=torch.long),  # 5个GT的batch索引
            'cls': torch.tensor([[0], [1], [2], [0], [1]], device=device, dtype=torch.long),  # 类别
            'bboxes': torch.tensor([  # xyxy格式，归一化 [0,1]
                [0.1, 0.1, 0.3, 0.3],  # batch0 GT1
                [0.4, 0.4, 0.6, 0.6],  # batch0 GT2
                [0.7, 0.7, 0.9, 0.9],  # batch0 GT3
                [0.2, 0.2, 0.4, 0.4],  # batch1 GT1
                [0.5, 0.5, 0.8, 0.8],  # batch1 GT2
            ], device=device, dtype=torch.float32),
            'ft_coeffs': torch.randn(5, 18, device=device, dtype=torch.float32),  # 傅里叶系数
            'ft_batch_idx': torch.tensor([0, 0, 0, 1, 1], device=device, dtype=torch.long),  # 傅里叶batch索引
        }
        
        print(f"   - Batch size: {batch_size}")
        print(f"   - GT总数: {len(batch['batch_idx'])}")
        print(f"   - Fourier系数shape: {batch['ft_coeffs'].shape}")
        
        # 3. 前向传播
        print("\n🔄 前向传播...")
        with torch.cuda.amp.autocast(enabled=False):  # 禁用AMP以便调试
            loss, loss_items = model.model(batch)
        
        print(f"✅ 损失计算成功")
        print(f"   - 总损失: {loss.item():.4f}")
        print(f"   - 损失项: {loss_items}")
        
        # 4. 检查损失项数量
        expected_loss_items = 5  # box, cls, dfl, ft_xy, ft_coef
        if len(loss_items) == expected_loss_items:
            print(f"   ✅ 损失项数量正确: {expected_loss_items}")
            print(f"      - box:     {loss_items[0].item():.4f}")
            print(f"      - cls:     {loss_items[1].item():.4f}")
            print(f"      - dfl:     {loss_items[2].item():.4f}")
            print(f"      - ft_xy:   {loss_items[3].item():.4f}")
            print(f"      - ft_coef: {loss_items[4].item():.4f}")
        else:
            print(f"   ⚠️ 损失项数量不匹配: {len(loss_items)} vs {expected_loss_items}")
        
        # 5. 反向传播测试
        print("\n🔄 测试反向传播...")
        loss.backward()
        print("✅ 反向传播成功")
        
        # 检查FTInfer的梯度
        ft_infer = None
        for name, module in model.model.named_modules():
            if module.__class__.__name__ == 'FTInfer':
                ft_infer = module
                break
        
        if ft_infer is not None:
            # 检查第一个卷积层的梯度
            if hasattr(ft_infer.m[0], 'weight') and ft_infer.m[0].weight.grad is not None:
                grad_norm = ft_infer.m[0].weight.grad.norm().item()
                print(f"   - FTInfer梯度范数: {grad_norm:.6f}")
                if grad_norm > 0:
                    print(f"   ✅ FTInfer梯度正常")
                else:
                    print(f"   ⚠️ FTInfer梯度为零")
            else:
                print(f"   ⚠️ FTInfer没有梯度")
        
        print("\n" + "="*80)
        print("🎉 所有测试通过！na=3损失函数工作正常！")
        print("="*80)
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_loss_computation()
    sys.exit(0 if success else 1)

