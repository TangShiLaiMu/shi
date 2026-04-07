#!/usr/bin/env python3
"""测试双检测头训练修复"""

import torch
from ultralytics import YOLO

def test_dual_head_training():
    print("🧪 测试双检测头训练修复")
    print("=" * 50)
    
    try:
        # 1. 加载模型
        print("📦 加载EdgeAware模型...")
        model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
        print("✅ 模型加载成功")
        
        # 2. 测试前向传播
        print("🔄 测试前向传播...")
        model.model.train()  # 设置为训练模式
        
        test_input = torch.randn(2, 3, 320, 320)  # [B, C, H, W]
        
        with torch.no_grad():
            output = model.model(test_input)
        
        print(f"✅ 训练模式前向传播成功")
        print(f"   输出类型: {type(output)}")
        if isinstance(output, list):
            print(f"   输出数量: {len(output)}")
            for i, out in enumerate(output):
                print(f"   输出 {i}: {out.shape}")
        elif hasattr(output, 'shape'):
            print(f"   输出形状: {output.shape}")
        
        # 3. 测试推理模式
        print("\n🚀 测试推理模式...")
        model.model.eval()  # 设置为推理模式
        
        with torch.no_grad():
            output = model.model(test_input)
        
        print(f"✅ 推理模式前向传播成功")
        print(f"   输出类型: {type(output)}")
        if isinstance(output, tuple):
            print(f"   输出数量: {len(output)}")
            for i, out in enumerate(output):
                if isinstance(out, list):
                    print(f"   输出 {i}: 列表，长度 {len(out)}")
                    for j, sub_out in enumerate(out):
                        print(f"     子输出 {j}: {sub_out.shape}")
                elif hasattr(out, 'shape'):
                    print(f"   输出 {i}: {out.shape}")
                else:
                    print(f"   输出 {i}: {type(out)}")
        
        # 4. 测试损失计算
        print("\n📊 测试损失计算...")
        model.model.train()  # 回到训练模式
        
        # 模拟批次数据
        batch = {
            'img': test_input,
            'cls': torch.randint(0, 3, (2, 5)),  # [B, max_targets]
            'bboxes': torch.rand(2, 5, 4),       # [B, max_targets, 4]
        }
        
        try:
            loss_output = model.model.loss(batch)
            print("✅ 损失计算成功")
            print(f"   损失类型: {type(loss_output)}")
            if hasattr(loss_output, 'item'):
                print(f"   损失值: {loss_output.item():.6f}")
        except Exception as e:
            print(f"❌ 损失计算失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        print("\n🎉 双检测头训练修复测试成功！")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_dual_head_training()
    print(f"\n结果: {'成功' if success else '失败'}")
