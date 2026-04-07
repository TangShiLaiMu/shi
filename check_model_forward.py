"""
检查EdgeAware模型的forward输出是否异常
对比标准YOLOv8n和EdgeAware的输出数值范围
"""
import torch
from ultralytics import YOLO
import yaml

def check_model_outputs():
    print("="*80)
    print("🔍 检查模型forward输出")
    print("="*80)
    
    # 1. 加载两个模型
    print("\n【步骤1】加载模型...")
    model_edgeaware = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    model_yolov8n = YOLO('yolov8n.pt')
    
    print("  ✓ EdgeAware模型已加载")
    print("  ✓ YOLOv8n模型已加载")
    
    # 2. 创建模拟输入
    print("\n【步骤2】创建模拟输入...")
    batch_size = 2
    img_size = 640
    dummy_input = torch.randn(batch_size, 3, img_size, img_size)
    print(f"  ✓ 输入形状: {dummy_input.shape}")
    print(f"  ✓ 输入值域: [{dummy_input.min():.4f}, {dummy_input.max():.4f}]")
    
    # 3. EdgeAware前向传播
    print("\n【步骤3】EdgeAware模型前向传播...")
    model_edgeaware.model.eval()
    
    with torch.no_grad():
        try:
            output_edgeaware = model_edgeaware.model(dummy_input)
            print(f"  ✓ 输出类型: {type(output_edgeaware)}")
            
            # 处理 tuple 输出（推理模式）
            if isinstance(output_edgeaware, tuple):
                print(f"  ✓ 输出为tuple，长度={len(output_edgeaware)}")
                output_edgeaware = output_edgeaware[0]  # 取第一个元素（通常是预测结果）
                print(f"  ✓ 提取第一个元素，类型={type(output_edgeaware)}")
            
            if isinstance(output_edgeaware, list):
                print(f"  ✓ 输出为list，长度={len(output_edgeaware)}")
                for i, out in enumerate(output_edgeaware):
                    if isinstance(out, torch.Tensor):
                        print(f"    层{i}: shape={out.shape}, 值域=[{out.min():.4f}, {out.max():.4f}], "
                              f"mean={out.mean():.4f}, std={out.std():.4f}")
                        
                        # 检查是否有异常值
                        if torch.isnan(out).any():
                            print(f"      ❌ 警告：包含NaN！")
                        if torch.isinf(out).any():
                            print(f"      ❌ 警告：包含Inf！")
                        if out.abs().max() > 1e6:
                            print(f"      ❌ 警告：数值过大（>1e6）！")
                        if out.abs().max() < 1e-6:
                            print(f"      ⚠️  警告：数值过小（<1e-6），可能导致梯度消失！")
            elif isinstance(output_edgeaware, torch.Tensor):
                print(f"  ✓ 输出为tensor，shape={output_edgeaware.shape}")
                print(f"    值域=[{output_edgeaware.min():.4f}, {output_edgeaware.max():.4f}]")
            else:
                print(f"  ⚠️  输出类型未知: {type(output_edgeaware)}")
                
        except Exception as e:
            print(f"  ❌ EdgeAware前向传播失败：{e}")
            import traceback
            traceback.print_exc()
            return
    
    # 4. YOLOv8n前向传播（对比基准）
    print("\n【步骤4】YOLOv8n模型前向传播（对比基准）...")
    model_yolov8n.model.eval()
    
    with torch.no_grad():
        try:
            output_yolov8n = model_yolov8n.model(dummy_input)
            print(f"  ✓ 输出类型: {type(output_yolov8n)}")
            
            if isinstance(output_yolov8n, list):
                print(f"  ✓ 输出为list，长度={len(output_yolov8n)}")
                for i, out in enumerate(output_yolov8n):
                    if isinstance(out, torch.Tensor):
                        print(f"    层{i}: shape={out.shape}, 值域=[{out.min():.4f}, {out.max():.4f}], "
                              f"mean={out.mean():.4f}, std={out.std():.4f}")
            else:
                print(f"  ✓ 输出为tensor，shape={output_yolov8n.shape}")
                
        except Exception as e:
            print(f"  ❌ YOLOv8n前向传播失败：{e}")
    
    # 5. 对比分析
    print("\n" + "="*80)
    print("📊 对比分析")
    print("="*80)
    
    if isinstance(output_edgeaware, list) and isinstance(output_yolov8n, list):
        print(f"EdgeAware输出层数: {len(output_edgeaware)}")
        print(f"YOLOv8n输出层数: {len(output_yolov8n)}")
        
        if len(output_edgeaware) == 6 and len(output_yolov8n) == 3:
            print("✓ EdgeAware是双检测头（Detect 3层 + FTInfer 3层）")
            print("\n检查Detect头（前3层）：")
            for i in range(3):
                edge_out = output_edgeaware[i]
                yolo_out = output_yolov8n[i]
                
                print(f"  P{i+3}层:")
                print(f"    EdgeAware: {edge_out.shape}, 值域=[{edge_out.min():.4f}, {edge_out.max():.4f}]")
                print(f"    YOLOv8n:   {yolo_out.shape}, 值域=[{yolo_out.min():.4f}, {yolo_out.max():.4f}]")
                
                # 检查形状是否匹配
                if edge_out.shape != yolo_out.shape:
                    print(f"    ❌ 形状不匹配！EdgeAware的Detect头输出异常！")
                
                # 检查数值范围是否合理（YOLOv8的输出通常在[-10, 10]范围内）
                if edge_out.abs().max() > 100:
                    print(f"    ❌ EdgeAware数值过大！可能导致损失计算异常！")
                if edge_out.abs().max() < 0.001:
                    print(f"    ❌ EdgeAware数值过小！可能导致梯度消失！")
            
            print("\nFTInfer头（后3层）：")
            for i in range(3, 6):
                ft_out = output_edgeaware[i]
                print(f"  FT-P{i-2}层: {ft_out.shape}, 值域=[{ft_out.min():.4f}, {ft_out.max():.4f}]")
    
    print("\n建议：")
    print("  如果EdgeAware的Detect头输出异常（数值过大/过小/NaN/Inf），说明backbone有问题")
    print("  重点检查：FourierFittingLayer、OptimizedGSCNN_edge的输出是否破坏了特征")
    print("="*80)

if __name__ == '__main__':
    check_model_outputs()

