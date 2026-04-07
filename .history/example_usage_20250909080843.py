#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
边缘特征增强YOLO使用示例
演示如何在实际训练中启用边缘感知损失函数
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def example_basic_usage():
    """基础使用示例"""
    print("=" * 60)
    print("基础使用示例：启用边缘感知损失")
    print("=" * 60)
    
    # 1. 创建模型
    model = YOLO('yolov8n.yaml')
    
    # 2. 启用边缘感知损失
    if hasattr(model, 'model'):
        model.model.use_edge_loss = True
        print("✓ 边缘感知损失已启用")
    
    # 3. 设置训练参数
    train_args = {
        'data': 'coco128.yaml',  # 数据集配置
        'epochs': 5,             # 训练轮数
        'batch': 4,              # 批次大小
        'imgsz': 640,            # 图像尺寸
        'device': 0,             # GPU设备
        'project': 'runs/example',
        'name': 'edge_enhanced',
        'exist_ok': True,
        
        # 边缘特征参数
        'use_edge_loss': True,
        'edge_weight': 0.5,
        'fourier_weight': 0.3,
        
        # 其他参数
        'verbose': True,
        'save': True,
        'plots': True
    }
    
    print("训练参数配置:")
    for key, value in train_args.items():
        if key.startswith('edge') or key.startswith('fourier') or key == 'use_edge_loss':
            print(f"  {key}: {value}")
    
    print("\n使用以下命令开始训练:")
    print("model.train(**train_args)")
    
    return model, train_args


def example_config_file_usage():
    """使用配置文件的示例"""
    print("\n" + "=" * 60)
    print("配置文件使用示例")
    print("=" * 60)
    
    print("1. 使用预定义的边缘增强配置文件:")
    print("   yolo train cfg=ultralytics/cfg/edge_enhanced.yaml")
    
    print("\n2. 使用自定义训练脚本:")
    print("   python train_with_edge_features.py --use-edge-loss --edge-weight 0.5 --fourier-weight 0.3")
    
    print("\n3. 编程方式启用:")
    print("""
   from ultralytics import YOLO
   
   model = YOLO('yolov8n.yaml')
   model.model.use_edge_loss = True
   
   results = model.train(
       data='your_dataset.yaml',
       epochs=100,
       use_edge_loss=True,
       edge_weight=0.5,
       fourier_weight=0.3
   )
   """)


def example_advanced_usage():
    """高级使用示例"""
    print("\n" + "=" * 60)
    print("高级使用示例：自适应权重调整")
    print("=" * 60)
    
    print("""
# 使用自适应权重调度器
from ultralytics.utils.enhanced_loss import AdaptiveLossScheduler

scheduler = AdaptiveLossScheduler(
    initial_edge_weight=0.5,
    initial_fourier_weight=0.3
)

# 在训练循环中调整权重
for epoch in range(epochs):
    # ... 训练代码 ...
    
    # 调整损失权重
    edge_weight, fourier_weight = scheduler.update_weights(
        epoch, edge_loss_history, fourier_loss_history
    )
    
    # 更新模型损失函数权重
    if hasattr(model.model, 'criterion'):
        model.model.criterion.edge_weight = edge_weight
        model.model.criterion.fourier_weight = fourier_weight
""")


def show_integration_status():
    """显示集成状态"""
    print("\n" + "=" * 60)
    print("集成状态检查")
    print("=" * 60)
    
    try:
        # 检查增强损失函数
        from ultralytics.utils.enhanced_loss import EdgeAwareDetectionLoss
        print("✅ EdgeAwareDetectionLoss 可用")
    except ImportError:
        print("❌ EdgeAwareDetectionLoss 不可用")
    
    try:
        # 检查逻辑修复模块
        from ultralytics.nn.modules.network.logic_fixes import apply_logic_fixes
        print("✅ 逻辑修复模块可用")
    except ImportError:
        print("❌ 逻辑修复模块不可用")
    
    try:
        # 检查边缘特征模块
        from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge
        print("✅ OptimizedGSCNN_edge 可用")
    except ImportError:
        print("❌ OptimizedGSCNN_edge 不可用")
    
    try:
        # 检查傅里叶处理器
        from ultralytics.nn.modules.network.fourier_edge_generator import SobelAttentionFourierProcessor
        print("✅ SobelAttentionFourierProcessor 可用")
    except ImportError:
        print("❌ SobelAttentionFourierProcessor 不可用")
    
    try:
        # 检查边缘融合模块
        from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
        print("✅ EdgeFusion 可用")
    except ImportError:
        print("❌ EdgeFusion 不可用")
    
    print("\n如果所有组件都可用，您可以开始使用边缘特征增强功能！")


if __name__ == '__main__':
    print("边缘特征增强YOLO使用示例\n")
    
    # 显示集成状态
    show_integration_status()
    
    # 基础使用示例
    model, train_args = example_basic_usage()
    
    # 配置文件使用示例
    example_config_file_usage()
    
    # 高级使用示例
    example_advanced_usage()
    
    print("\n" + "=" * 60)
    print("🎉 示例完成！")
    print("选择一种方式开始使用边缘特征增强功能：")
    print("1. 运行: python train_with_edge_features.py --use-edge-loss")
    print("2. 运行: yolo train cfg=ultralytics/cfg/edge_enhanced.yaml")
    print("3. 使用编程方式如上所示")
    print("=" * 60)
