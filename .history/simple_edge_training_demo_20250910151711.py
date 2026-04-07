#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的边缘增强训练演示
避免复杂配置，专注于功能演示
"""

import sys
import os
import torch
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def main():
    """简化的主训练函数"""
    print("🚀 简化的边缘增强YOLO训练演示")
    print("=" * 50)
    
    try:
        # 1. 创建标准YOLO模型
        LOGGER.info("创建YOLO模型...")
        model = YOLO('yolov8n.pt')  # 使用预训练模型
        LOGGER.info("✅ 模型创建成功")
        
        # 2. 尝试启用边缘感知损失
        try:
            if hasattr(model, 'model') and hasattr(model.model, '__dict__'):
                model.model.use_edge_loss = True
                LOGGER.info("✅ 边缘感知损失已启用")
            else:
                LOGGER.info("⚠️  标准模型，跳过边缘损失设置")
        except Exception as e:
            LOGGER.warning(f"⚠️  边缘损失设置失败: {e}")
        
        # 3. 简化的训练参数
        train_args = {
            'data': 'coco128.yaml',
            'epochs': 3,  # 非常少的轮数用于演示
            'batch': 2,   # 小批次
            'imgsz': 320, # 小尺寸
            'device': 'cpu',  # 使用CPU
            'verbose': True,
            'project': 'runs/simple_demo',
            'name': 'edge_demo',
            'exist_ok': True,
            'save': False,  # 不保存模型
            'plots': False, # 不生成图表
            'val': False,   # 跳过验证
        }
        
        # 4. 显示配置
        LOGGER.info("训练配置:")
        for key, value in train_args.items():
            LOGGER.info(f"  {key}: {value}")
        
        # 5. 开始训练
        LOGGER.info("开始训练...")
        results = model.train(**train_args)
        
        if results:
            LOGGER.info("✅ 训练完成!")
            return True
        else:
            LOGGER.warning("⚠️  训练结果为空")
            return False
            
    except Exception as e:
        LOGGER.error(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_components():
    """测试各个组件是否可用"""
    print("\n🧪 测试组件可用性")
    print("-" * 30)
    
    components = [
        ('OptimizedGSCNN_edge', 'ultralytics.nn.modules.network.model3'),
        ('EdgeFusion', 'ultralytics.nn.modules.network.edge_fusion'),
        ('EdgeAwareDetectionLoss', 'ultralytics.utils.enhanced_loss'),
        ('SobelAttentionFourierProcessor', 'ultralytics.nn.modules.network.fourier_edge_generator'),
        ('global_state', 'ultralytics.nn.modules.network.global_state'),
    ]
    
    available_components = []
    
    for comp_name, module_path in components:
        try:
            module = __import__(module_path, fromlist=[comp_name])
            component = getattr(module, comp_name)
            LOGGER.info(f"✅ {comp_name}: 可用")
            available_components.append(comp_name)
        except Exception as e:
            LOGGER.error(f"❌ {comp_name}: 不可用 ({e})")
    
    return available_components


def create_minimal_config():
    """创建最小化的边缘增强配置"""
    print("\n📝 创建最小化配置")
    print("-" * 30)
    
    minimal_config = """
# 最小化边缘增强配置示例
from ultralytics import YOLO

# 方法1: 使用标准模型 + 手动启用边缘功能
model = YOLO('yolov8n.pt')
if hasattr(model, 'model'):
    model.model.use_edge_loss = True

# 训练
results = model.train(
    data='coco128.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device='cpu',
    project='runs/edge_demo'
)

# 方法2: 直接在训练参数中指定
results = model.train(
    data='coco128.yaml',
    epochs=5,
    use_edge_loss=True,
    edge_weight=0.3,
    fourier_weight=0.2
)
"""
    
    with open('minimal_edge_config.py', 'w', encoding='utf-8') as f:
        f.write(minimal_config)
    
    LOGGER.info("✅ 最小化配置已保存到 'minimal_edge_config.py'")


if __name__ == '__main__':
    print("简化的边缘增强YOLO训练演示")
    print("专注于核心功能，避免复杂配置问题")
    print("=" * 50)
    
    # 检查环境
    LOGGER.info(f"PyTorch版本: {torch.__version__}")
    LOGGER.info(f"CUDA可用: {torch.cuda.is_available()}")
    
    # 测试组件
    available = test_components()
    
    # 创建配置
    create_minimal_config()
    
    # 执行训练
    if len(available) >= 3:  # 至少3个组件可用
        LOGGER.info("组件检查通过，开始训练演示...")
        success = main()
    else:
        LOGGER.warning("组件不足，跳过训练演示")
        success = False
    
    # 最终结果
    print("\n" + "=" * 50)
    if success:
        print("🎉 简化演示执行成功！")
        print("\n📁 输出:")
        print("- 训练日志: runs/simple_demo/")
        print("- 配置示例: minimal_edge_config.py")
    else:
        print("⚠️  演示执行遇到问题，但组件测试完成")
    
    print("\n💡 下一步:")
    print("1. 查看 minimal_edge_config.py 了解基本用法")
    print("2. 根据需要调整训练参数")
    print("3. 使用自己的数据集替换 coco128.yaml")
    print("=" * 50)








