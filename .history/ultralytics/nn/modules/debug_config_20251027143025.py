#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全局调试配置
控制训练时的详细日志输出
"""

# 全局调试开关
DEBUG_MODE = False  # 设为False可禁用所有调试输出，加速训练

# 细分控制
DEBUG_EDGE_DETECTION = False  # OptimizedGSCNN_edge调试输出
DEBUG_FOURIER_PROCESSOR = False  # SobelAttentionFourierProcessor调试输出  
DEBUG_EDGE_FUSION = False  # EdgeFusion调试输出
DEBUG_FOURIER_COEFFS = False  # 傅里叶系数计算调试输出

def should_print(category='general'):
    """
    判断是否应该打印调试信息
    
    Args:
        category: 调试类别 ('general', 'edge', 'fourier', 'fusion', 'coeffs')
    
    Returns:
        bool: 是否应该打印
    """
    if not DEBUG_MODE:
        return False
    
    category_flags = {
        'general': True,
        'edge': DEBUG_EDGE_DETECTION,
        'fourier': DEBUG_FOURIER_PROCESSOR,
        'fusion': DEBUG_EDGE_FUSION,
        'coeffs': DEBUG_FOURIER_COEFFS
    }
    
    return category_flags.get(category, False)

def debug_print(message, category='general'):
    """
    条件化打印调试信息
    
    Args:
        message: 要打印的消息
        category: 调试类别
    """
    if should_print(category):
        print(message)

