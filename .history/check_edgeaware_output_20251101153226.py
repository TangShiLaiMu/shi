#!/usr/bin/env python3
"""
检查EdgeAware模型的前向传播输出
找出哪个模块输出了错误的维度
"""
import torch
from ultralytics import YOLO

def check_model_forward():
    """检查模型前向传播"""
    print("="*80)
    print("🔬 检查EdgeAware模型前向传播")
    print("="*80)
    
    # 加载EdgeAware模型
    print("\n加载模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    model.model.eval()
    
    # 创建测试输入
    print("创建测试输入...")
    x = torch.randn(1, 3, 640, 640)
    
    print("\n开始逐层检查：")
    print("-"*80)
    
    # 逐层执行并检查输出
    for i, m in enumerate(model.model.model):
        try:
            # 获取模块名称
            module_name = m.__class__.__name__
            
            # 执行模块
            if isinstance(m.f, int):
                # 单输入
                if m.f == -1:
                    x_out = m(x)
                else:
                    # 需要从之前的层获取
                    print(f"  层{i:2d}: {module_name:30s} - 跳过（需要特定输入）")
                    continue
            elif isinstance(m.f, list):
                # 多输入
                print(f"  层{i:2d}: {module_name:30s} - 跳过（多输入）")
                continue
            else:
                x_out = m(x)
            
            # 检查输出
            if isinstance(x_out, torch.Tensor):
                print(f"  层{i:2d}: {module_name:30s} - 输出shape: {tuple(x_out.shape)}")
                
                # 检查异常维度
                if len(x_out.shape) != 4:
                    print(f"    ⚠️  警告：期望4D张量，但得到{len(x_out.shape)}D")
                elif x_out.shape[1] < 16 or x_out.shape[1] > 1024:
                    print(f"    ⚠️  警告：通道数异常 (期望16-1024，得到{x_out.shape[1]})")
                
                x = x_out  # 更新输入为当前输出
                
            elif isinstance(x_out, (list, tuple)):
                print(f"  层{i:2d}: {module_name:30s} - 输出{len(x_out)}个张量")
                for j, out in enumerate(x_out):
                    if isinstance(out, torch.Tensor):
                        print(f"    [{j}] shape: {tuple(out.shape)}")
                        
        except Exception as e:
            print(f"  层{i:2d}: {module_name:30s} - ❌ 错误: {e}")
            break
    
    print("-"*80)
    
    # 完整前向传播测试
    print("\n\n执行完整前向传播...")
    try:
        with torch.no_grad():
            output = model.model(torch.randn(2, 3, 640, 640))
        
        print(f"✅ 完整前向传播成功")
        
        if isinstance(output, (list, tuple)):
            print(f"输出{len(output)}个元素：")
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    print(f"  [{i}] shape: {tuple(out.shape)}")
                elif isinstance(out, list):
                    print(f"  [{i}] 包含{len(out)}个张量:")
                    for j, t in enumerate(out):
                        if isinstance(t, torch.Tensor):
                            print(f"    [{j}] shape: {tuple(t.shape)}")
        else:
            print(f"输出shape: {tuple(output.shape)}")
            
    except Exception as e:
        print(f"❌ 完整前向传播失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("🔍 检查要点：")
    print("  1. 查找输出维度异常的层（特别是<16或>1024通道）")
    print("  2. 查找非4D张量输出（除了检测头）")
    print("  3. 检查OptimizedGSCNN_edge, FourierFittingLayer, EdgeFusion的输出")
    print("="*80)

if __name__ == '__main__':
    check_model_forward()


"""
检查EdgeAware模型的前向传播输出
找出哪个模块输出了错误的维度
"""
import torch
from ultralytics import YOLO

def check_model_forward():
    """检查模型前向传播"""
    print("="*80)
    print("🔬 检查EdgeAware模型前向传播")
    print("="*80)
    
    # 加载EdgeAware模型
    print("\n加载模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    model.model.eval()
    
    # 创建测试输入
    print("创建测试输入...")
    x = torch.randn(1, 3, 640, 640)
    
    print("\n开始逐层检查：")
    print("-"*80)
    
    # 逐层执行并检查输出
    for i, m in enumerate(model.model.model):
        try:
            # 获取模块名称
            module_name = m.__class__.__name__
            
            # 执行模块
            if isinstance(m.f, int):
                # 单输入
                if m.f == -1:
                    x_out = m(x)
                else:
                    # 需要从之前的层获取
                    print(f"  层{i:2d}: {module_name:30s} - 跳过（需要特定输入）")
                    continue
            elif isinstance(m.f, list):
                # 多输入
                print(f"  层{i:2d}: {module_name:30s} - 跳过（多输入）")
                continue
            else:
                x_out = m(x)
            
            # 检查输出
            if isinstance(x_out, torch.Tensor):
                print(f"  层{i:2d}: {module_name:30s} - 输出shape: {tuple(x_out.shape)}")
                
                # 检查异常维度
                if len(x_out.shape) != 4:
                    print(f"    ⚠️  警告：期望4D张量，但得到{len(x_out.shape)}D")
                elif x_out.shape[1] < 16 or x_out.shape[1] > 1024:
                    print(f"    ⚠️  警告：通道数异常 (期望16-1024，得到{x_out.shape[1]})")
                
                x = x_out  # 更新输入为当前输出
                
            elif isinstance(x_out, (list, tuple)):
                print(f"  层{i:2d}: {module_name:30s} - 输出{len(x_out)}个张量")
                for j, out in enumerate(x_out):
                    if isinstance(out, torch.Tensor):
                        print(f"    [{j}] shape: {tuple(out.shape)}")
                        
        except Exception as e:
            print(f"  层{i:2d}: {module_name:30s} - ❌ 错误: {e}")
            break
    
    print("-"*80)
    
    # 完整前向传播测试
    print("\n\n执行完整前向传播...")
    try:
        with torch.no_grad():
            output = model.model(torch.randn(2, 3, 640, 640))
        
        print(f"✅ 完整前向传播成功")
        
        if isinstance(output, (list, tuple)):
            print(f"输出{len(output)}个元素：")
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    print(f"  [{i}] shape: {tuple(out.shape)}")
                elif isinstance(out, list):
                    print(f"  [{i}] 包含{len(out)}个张量:")
                    for j, t in enumerate(out):
                        if isinstance(t, torch.Tensor):
                            print(f"    [{j}] shape: {tuple(t.shape)}")
        else:
            print(f"输出shape: {tuple(output.shape)}")
            
    except Exception as e:
        print(f"❌ 完整前向传播失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("🔍 检查要点：")
    print("  1. 查找输出维度异常的层（特别是<16或>1024通道）")
    print("  2. 查找非4D张量输出（除了检测头）")
    print("  3. 检查OptimizedGSCNN_edge, FourierFittingLayer, EdgeFusion的输出")
    print("="*80)

if __name__ == '__main__':
    check_model_forward()

