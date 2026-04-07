#!/usr/bin/env python3
"""
EdgeAware模型最小化测试 - 找出问题根源
"""
from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print("="*80)
    print("🧪 EdgeAware模型最小化测试")
    print("="*80)
    
    # 首先测试模型能否正常加载和前向传播
    print("\n[1/3] 测试模型加载...")
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ 模型加载成功")
        print(f"   参数总数: {sum(p.numel() for p in model.model.parameters()):,}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        exit(1)
    
    # 测试前向传播
    print("\n[2/3] 测试前向传播...")
    try:
        model.model.eval()
        with torch.no_grad():
            dummy_input = torch.randn(2, 3, 640, 640)
            output = model.model(dummy_input)
        
        print("✅ 前向传播成功")
        if isinstance(output, (list, tuple)):
            print(f"   输出类型: list/tuple, 长度: {len(output)}")
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    print(f"   输出[{i}] shape: {tuple(out.shape)}")
                elif isinstance(out, list):
                    print(f"   输出[{i}] 是list, 长度: {len(out)}")
        else:
            print(f"   输出shape: {tuple(output.shape)}")
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # 测试训练1个batch
    print("\n[3/3] 测试训练1个epoch...")
    print("-"*80)
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='edgeaware_minimal',
            verbose=False,
            exist_ok=True,
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        print("-"*80)
        print("✅ 训练完成")
        
        # 检查关键指标
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print(f"\n关键指标检查：")
            print(f"  Instances: {metrics.get('train/instances', 'N/A')}")
            print(f"  box_loss: {metrics.get('train/box_loss', 'N/A')}")
            print(f"  cls_loss: {metrics.get('train/cls_loss', 'N/A')}")
            print(f"  dfl_loss: {metrics.get('train/dfl_loss', 'N/A')}")
            
            # 判断是否异常
            instances = metrics.get('train/instances', 0)
            box_loss = metrics.get('train/box_loss', 0)
            
            if instances < 10:
                print(f"\n⚠️  警告：Instances太低 ({instances}), 期望>100")
            if box_loss == 0 or box_loss < 0.01:
                print(f"\n⚠️  警告：box_loss异常 ({box_loss}), 期望>1.0")
                
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    print("\n" + "="*80)
    print("💡 诊断建议：")
    print("  1. 如果前向传播成功但训练失败 → 检查loss计算")
    print("  2. 如果Instances<10 → TaskAlignedAssigner问题")
    print("  3. 如果box_loss=0 → 检测头或特征维度问题")
    print("  4. 查看完整日志： runs/detect/edgeaware_minimal/")
    print("="*80)

