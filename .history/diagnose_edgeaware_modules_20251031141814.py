#!/usr/bin/env python3
"""
逐步诊断EdgeAware自定义模块
目标：找出导致box_loss=0的具体模块
"""
import torch
from ultralytics import YOLO
import sys

def test_model_config(config_name, description):
    """测试特定配置的模型"""
    print("\n" + "="*80)
    print(f"🧪 测试: {description}")
    print("="*80)
    
    try:
        model = YOLO(config_name)
        
        # 打印模型摘要
        print(f"\n模型层数: {len(model.model.model)}")
        print(f"参数总数: {sum(p.numel() for p in model.model.parameters()):,}")
        
        # 训练1个epoch快速验证
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name=f'diagnose_{config_name.split("/")[-1].replace(".yaml", "")}',
            verbose=False,
            exist_ok=True,
            
            # 禁用数据增强加快测试
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print(f"✅ {description} - 训练完成")
        return True
        
    except Exception as e:
        print(f"❌ {description} - 失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_test_configs():
    """创建测试用的配置文件"""
    from pathlib import Path
    import yaml
    
    # 读取完整EdgeAware配置
    with open('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', 'r', encoding='utf-8') as f:
        full_config = yaml.safe_load(f)
    
    test_configs = []
    
    # 测试1: 完全标准YOLOv8n（无任何自定义模块）
    print("\n创建测试配置1: 标准YOLOv8n...")
    test_configs.append(('yolov8n.yaml', '标准YOLOv8n（基线）'))
    
    # 测试2: 只替换OptimizedGSCNN_edge为标准Conv
    print("创建测试配置2: 替换OptimizedGSCNN_edge...")
    config2 = full_config.copy()
    config2['backbone'][0] = [-1, 1, 'Conv', [3, 16, 3, 2]]  # 替换OptimizedGSCNN_edge
    config2['backbone'][9] = [8, 1, 'SPPF', [256, 256, 5]]  # 移除FourierFittingLayer
    config2['backbone'][10] = [-1, 1, 'nn.Upsample', [None, 2, 'nearest']]  # 调整后续层
    
    with open('test_config_no_gscnn.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(config2, f)
    test_configs.append(('test_config_no_gscnn.yaml', '无OptimizedGSCNN_edge'))
    
    # 测试3: 只移除EdgeFusion
    print("创建测试配置3: 移除EdgeFusion...")
    config3 = full_config.copy()
    # 找到EdgeFusion层并替换为identity或注释掉
    for i, layer in enumerate(config3['backbone']):
        if len(layer) > 2 and 'EdgeFusion' in str(layer[2]):
            print(f"  找到EdgeFusion在层{i}")
            # 替换为简单的Conv保持通道不变
            config3['backbone'][i] = [-1, 1, 'nn.Identity', []]
            break
    
    with open('test_config_no_edgefusion.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(config3, f)
    test_configs.append(('test_config_no_edgefusion.yaml', '无EdgeFusion'))
    
    # 测试4: 只移除FourierFittingLayer
    print("创建测试配置4: 移除FourierFittingLayer...")
    config4 = full_config.copy()
    for i, layer in enumerate(config4['backbone']):
        if len(layer) > 2 and 'FourierFittingLayer' in str(layer[2]):
            print(f"  找到FourierFittingLayer在层{i}")
            # 直接返回输入
            config4['backbone'][i] = [8, 1, 'nn.Identity', []]
            break
    
    with open('test_config_no_fourier.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(config4, f)
    test_configs.append(('test_config_no_fourier.yaml', '无FourierFittingLayer'))
    
    return test_configs

if __name__ == '__main__':
    print("="*80)
    print("🔬 EdgeAware模块诊断工具")
    print("="*80)
    print("目标：找出导致box_loss=0的模块")
    print()
    print("策略：")
    print("  1. 测试标准YOLOv8n（确认baseline）")
    print("  2. 逐个移除自定义模块")
    print("  3. 对比Instances和box_loss")
    print("="*80)
    
    # 创建测试配置
    test_configs = create_test_configs()
    
    # 逐个测试
    results = {}
    for config_file, description in test_configs:
        success = test_model_config(config_file, description)
        results[description] = success
    
    # 总结
    print("\n" + "="*80)
    print("📊 诊断结果总结")
    print("="*80)
    for desc, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"{status}: {desc}")
    
    print("\n" + "="*80)
    print("🔍 分析建议：")
    print("  - 查看各配置的训练日志中的Instances和box_loss")
    print("  - 如果某个配置正常（Instances>0, box_loss>0），说明被移除的模块有问题")
    print("  - 检查 runs/detect/ 目录下的各个实验结果")
    print("="*80)

