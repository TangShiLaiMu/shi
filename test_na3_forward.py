#!/usr/bin/env python3
"""
测试FTInfer na=3升级后的前向传播

用法:
    python test_na3_forward.py
"""

import torch
import sys
from pathlib import Path

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO

def test_forward():
    """测试前向传播"""
    print("="*80)
    print("🧪 测试FTInfer na=3前向传播")
    print("="*80)
    
    try:
        # 1. 加载模型
        print("\n📂 加载模型...")
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-DualHead.yaml')
        print("✅ 模型加载成功")
        
        # 2. 检查FTInfer模块
        print("\n🔍 检查FTInfer模块...")
        ft_infer = None
        for name, module in model.model.named_modules():
            if module.__class__.__name__ == 'FTInfer':
                ft_infer = module
                break
        
        if ft_infer is None:
            print("❌ 未找到FTInfer模块")
            return False
        
        print(f"✅ 找到FTInfer模块:")
        print(f"   - nl (层数): {ft_infer.nl}")
        print(f"   - na (Anchor数): {ft_infer.na}")
        print(f"   - ft_coef: {ft_infer.ft_coef}")
        print(f"   - ft_length: {ft_infer.ft_length}")
        print(f"   - anchors shape: {ft_infer.anchors.shape}")
        
        if ft_infer.na != 3:
            print(f"❌ na应该是3，但实际是{ft_infer.na}")
            return False
        
        # 3. 测试前向传播
        print("\n🔄 测试前向传播...")
        x = torch.randn(2, 3, 640, 640)  # batch=2
        print(f"   输入shape: {x.shape}")
        
        # 训练模式
        model.model.train()
        with torch.no_grad():
            outputs_train = model.model(x)
        
        print(f"\n✅ 训练模式前向传播成功")
        print(f"   输出数量: {len(outputs_train)}")
        
        # 检查FTInfer的输出
        detect_idx = None
        ftinfer_idx = None
        for i, m in enumerate(model.model.model):
            if m.__class__.__name__ == 'Detect':
                detect_idx = i
            elif m.__class__.__name__ == 'FTInfer':
                ftinfer_idx = i
        
        print(f"\n   模块索引:")
        print(f"   - Detect: {detect_idx}")
        print(f"   - FTInfer: {ftinfer_idx}")
        
        # FTInfer输出应该在outputs中
        if ftinfer_idx is not None:
            # 根据模型结构，FTInfer的输出应该在第4-6位（Detect在1-3位）
            for i in range(len(outputs_train)):
                out = outputs_train[i]
                if len(out.shape) == 5:  # [bs, na, H, W, ft_length]
                    print(f"\n   输出 {i} (FTInfer):")
                    print(f"      shape: {out.shape}")
                    bs, na, h, w, ft_len = out.shape
                    if na == 3:
                        print(f"      ✅ na=3 正确！")
                    else:
                        print(f"      ❌ na={na}，应该是3")
                        return False
        
        # 4. 推理模式
        print("\n🔄 测试推理模式...")
        model.model.eval()
        with torch.no_grad():
            outputs_eval = model.model(x)
        
        print(f"✅ 推理模式前向传播成功")
        
        # 检查推理输出
        if isinstance(outputs_eval, tuple) and len(outputs_eval) == 2:
            inference_outputs, raw_outputs = outputs_eval
            print(f"   - 解码输出: {len(inference_outputs)} 个层")
            print(f"   - 原始输出: {len(raw_outputs)} 个层")
            
            # 检查FTInfer推理输出
            for i, out in enumerate(inference_outputs):
                if len(out.shape) == 5:  # [bs, na, H, W, ft_length]
                    print(f"\n   FTInfer推理输出 {i}:")
                    print(f"      shape: {out.shape}")
                    bs, na, h, w, ft_len = out.shape
                    if na == 3:
                        print(f"      ✅ na=3 正确！")
                    else:
                        print(f"      ❌ na={na}，应该是3")
        
        print("\n" + "="*80)
        print("🎉 所有测试通过！na=3升级成功！")
        print("="*80)
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_forward()
    sys.exit(0 if success else 1)

