# Ultralytics YOLO 🚀, AGPL-3.0 license
"""可视化配置加载器"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from .feature_visualizer import viz_config, enable_feature_visualization, disable_feature_visualization

def load_visualization_config(config_path: str = "feature_viz_config.yaml") -> Dict[str, Any]:
    """
    加载可视化配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        print(f"⚠️ 配置文件不存在: {config_path}, 使用默认配置")
        return get_default_config()
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"✅ 已加载配置文件: {config_path}")
        return config
    except Exception as e:
        print(f"❌ 加载配置文件失败: {e}, 使用默认配置")
        return get_default_config()

def get_default_config() -> Dict[str, Any]:
    """获取默认配置"""
    return {
        'visualization': {
            'enabled': False,
            'save_dir': 'feature_viz_output',
            'save_every_n_steps': 10,
            'max_channels': 16,
            'batch_idx': 0,
            'async_save': True
        },
        'modules': {
            'fourier_fitting': True,
            'edge_fusion': True,
            'sobel_attention': True,
            'backbone_features': False
        },
        'training': {
            'enabled': False,
            'save_every_n_steps': 50,
            'modules': {
                'fourier_fitting': True,
                'edge_fusion': True,
                'sobel_attention': False,
                'backbone_features': False
            }
        },
        'inference': {
            'enabled': True,
            'save_every_n_steps': 1,
            'modules': {
                'fourier_fitting': True,
                'edge_fusion': True,
                'sobel_attention': True,
                'backbone_features': True
            }
        }
    }

def apply_visualization_config(config: Dict[str, Any], mode: str = "inference"):
    """
    应用可视化配置
    
    Args:
        config: 配置字典
        mode: 模式 ("training" 或 "inference")
    """
    if mode not in ["training", "inference"]:
        print(f"❌ 未知模式: {mode}, 使用 inference")
        mode = "inference"
    
    # 获取基础配置
    base_config = config.get('visualization', {})
    mode_config = config.get(mode, {})
    
    # 合并配置
    enabled = mode_config.get('enabled', base_config.get('enabled', False))
    
    if enabled:
        save_dir = base_config.get('save_dir', 'feature_viz_output')
        save_every_n_steps = mode_config.get('save_every_n_steps', base_config.get('save_every_n_steps', 10))
        max_channels = base_config.get('max_channels', 16)
        batch_idx = base_config.get('batch_idx', 0)
        async_save = base_config.get('async_save', True)
        
        # 获取模块配置
        base_modules = config.get('modules', {})
        mode_modules = mode_config.get('modules', {})
        modules = {**base_modules, **mode_modules}
        
        enable_feature_visualization(
            save_dir=save_dir,
            save_every_n_steps=save_every_n_steps,
            modules=modules,
            max_channels=max_channels,
            batch_idx=batch_idx,
            async_save=async_save
        )
        
        print(f"✅ 已启用 {mode} 模式的特征可视化")
    else:
        disable_feature_visualization()
        print(f"🔴 {mode} 模式的特征可视化已禁用")

def setup_visualization_from_config(config_path: str = "feature_viz_config.yaml", 
                                   mode: str = "inference"):
    """
    从配置文件设置可视化
    
    Args:
        config_path: 配置文件路径
        mode: 模式 ("training" 或 "inference")
    """
    config = load_visualization_config(config_path)
    apply_visualization_config(config, mode)

def create_sample_config(output_path: str = "feature_viz_config.yaml"):
    """创建示例配置文件"""
    config = get_default_config()
    
    # 添加注释
    yaml_content = """# 特征可视化配置文件
# Feature Visualization Configuration

# 基础设置
visualization:
  enabled: false                    # 是否启用可视化 (true/false)
  save_dir: "feature_viz_output"    # 保存目录
  save_every_n_steps: 10           # 每N步保存一次
  max_channels: 16                 # 最大显示通道数
  batch_idx: 0                     # 要可视化的batch索引
  async_save: true                 # 是否异步保存

# 模块选择 - 控制哪些模块进行可视化
modules:
  fourier_fitting: true            # 傅里叶拟合层特征
  edge_fusion: true                # 边缘融合特征  
  sobel_attention: true            # Sobel注意力特征
  backbone_features: false         # 骨干网络特征

# 训练时的可视化设置
training:
  enabled: false                   # 训练时是否启用
  save_every_n_steps: 50          # 训练时保存频率（较低）
  modules:
    fourier_fitting: true
    edge_fusion: true
    sobel_attention: false         # 训练时关闭计算密集的模块
    backbone_features: false

# 推理时的可视化设置  
inference:
  enabled: true                    # 推理时是否启用
  save_every_n_steps: 1           # 推理时每步都保存
  modules:
    fourier_fitting: true
    edge_fusion: true
    sobel_attention: true
    backbone_features: true
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 已创建示例配置文件: {output_path}")

# 导出主要接口
__all__ = [
    'load_visualization_config',
    'apply_visualization_config', 
    'setup_visualization_from_config',
    'create_sample_config',
    'get_default_config'
]

