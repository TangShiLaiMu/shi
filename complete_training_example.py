#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的傅里叶+边缘增强YOLO训练示例
展示如何使用所有功能和损失函数
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.nn.modules.network.logic_fixes import apply_logic_fixes


def main():
    """主训练函数"""
    print("🚀 开始傅里叶+边缘增强YOLO训练")
    print("=" * 60)
    
    # 1. 应用逻辑修复
    LOGGER.info("应用逻辑修复...")
    apply_logic_fixes()
    
    # 2. 创建模型（使用边缘增强配置）
    LOGGER.info("创建边缘增强模型...")
    model_config = 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
    
    if not os.path.exists(model_config):
        LOGGER.warning(f"配置文件不存在: {model_config}")
        LOGGER.info("使用标准配置文件...")
        model = YOLO('yolov8n.pt')  # 使用预训练模型
    else:
        model = YOLO(model_config)
    
    # 3. 启用边缘感知损失
    LOGGER.info("启用边缘感知损失函数...")
    if hasattr(model, 'model'):
        model.model.use_edge_loss = True
        LOGGER.info("✅ 边缘感知损失已启用")
    else:
        LOGGER.warning("⚠️  无法启用边缘感知损失")
    
    # 4. 配置训练参数
    train_args = {
        # 基础训练参数
        'data': 'coco128.yaml',  # 使用COCO128数据集进行演示
        'epochs': 10,            # 演示用较少轮数
        'batch': 4,              # 较小批次以适应GPU内存
        'imgsz': 640,            # 标准图像尺寸
        'device': 'cpu',         # 强制使用CPU避免CUDA问题
        
        # 边缘特征增强参数 (注释掉避免配置错误)
        # 'use_edge_loss': True,
        # 'edge_weight': 0.5,      # 边缘损失权重
        # 'fourier_weight': 0.3,   # 傅里叶损失权重
        
        # 优化器设置
        'optimizer': 'SGD',
        'lr0': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        
        # 学习率调度
        'lrf': 0.01,
        'cos_lr': False,
        
        # 数据增强
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        
        # 保存和日志设置
        'project': 'runs/fourier_edge_enhanced',
        'name': 'yolov8_enhanced_demo',
        'save': True,
        'save_period': 5,
        'exist_ok': True,
        'verbose': True,
        'plots': True,
        
        # 验证设置
        'val': True,
        'split': 'val',
        'save_json': False,
        'save_hybrid': False,
        'conf': 0.001,
        'iou': 0.6,
        'max_det': 300,
        'half': False,
        'dnn': False,
        'plots': True,
        
        # 其他设置
        'patience': 50,
        'close_mosaic': 10,
        'resume': False,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'freeze': None,
        'multi_scale': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val_period': 1,
    }
    
    # 5. 显示训练配置
    LOGGER.info("训练配置:")
    key_params = ['data', 'epochs', 'batch', 'imgsz', 'device', 'optimizer', 'lr0']
    for key in key_params:
        if key in train_args:
            LOGGER.info(f"  {key}: {train_args[key]}")
    
    # 显示边缘特征状态
    edge_status = getattr(model.model, 'use_edge_loss', False) if hasattr(model, 'model') else False
    LOGGER.info(f"  边缘特征增强: {edge_status}")
    
    # 6. 开始训练
    LOGGER.info("开始训练...")
    try:
        results = model.train(**train_args)
        LOGGER.info("✅ 训练完成!")
        
        # 7. 显示训练结果
        if results:
            LOGGER.info("训练结果:")
            if hasattr(results, 'results_dict'):
                for key, value in results.results_dict.items():
                    LOGGER.info(f"  {key}: {value}")
        
        # 8. 进行验证
        LOGGER.info("开始验证...")
        val_results = model.val()
        LOGGER.info("✅ 验证完成!")
        
        if val_results:
            LOGGER.info("验证结果:")
            for metric in ['box_map', 'box_map50', 'box_map75']:
                if hasattr(val_results, metric):
                    value = getattr(val_results, metric)
                    LOGGER.info(f"  {metric}: {value:.4f}")
        
        # 9. 保存最终模型
        model_save_path = 'runs/fourier_edge_enhanced/yolov8_enhanced_demo/weights/best.pt'
        if os.path.exists(model_save_path):
            LOGGER.info(f"✅ 最佳模型已保存到: {model_save_path}")
        
        return True
        
    except Exception as e:
        LOGGER.error(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference():
    """测试推理功能"""
    LOGGER.info("\n🔍 测试推理功能...")
    
    try:
        # 查找训练好的模型
        model_path = 'runs/fourier_edge_enhanced/yolov8_enhanced_demo/weights/best.pt'
        if not os.path.exists(model_path):
            LOGGER.warning("未找到训练好的模型，使用默认模型进行测试")
            model_path = 'yolov8n.pt'
        
        # 加载模型
        model = YOLO(model_path)
        
        # 测试图像路径
        test_images = [
            'https://ultralytics.com/images/bus.jpg',  # 在线测试图像
            'https://ultralytics.com/images/zidane.jpg'
        ]
        
        # 进行推理
        for img_url in test_images:
            LOGGER.info(f"推理图像: {img_url}")
            results = model(img_url, save=True, project='runs/inference_test')
            
            if results:
                for r in results:
                    LOGGER.info(f"检测到 {len(r.boxes)} 个目标")
        
        LOGGER.info("✅ 推理测试完成")
        return True
        
    except Exception as e:
        LOGGER.error(f"❌ 推理测试失败: {e}")
        return False


if __name__ == '__main__':
    print("傅里叶+边缘增强YOLO完整训练示例")
    print("此脚本演示如何使用所有增强功能进行训练")
    print("=" * 60)
    
    # 检查环境
    import torch
    LOGGER.info(f"PyTorch版本: {torch.__version__}")
    LOGGER.info(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        LOGGER.info(f"CUDA设备数量: {torch.cuda.device_count()}")
        LOGGER.info(f"当前CUDA设备: {torch.cuda.current_device()}")
    
    # 执行训练
    training_success = main()
    
    # 执行推理测试
    if training_success:
        inference_success = test_inference()
    else:
        inference_success = False
    
    # 最终结果
    print("\n" + "=" * 60)
    if training_success and inference_success:
        print("🎉 完整示例执行成功！")
        print("\n📁 输出文件:")
        print("- 训练结果: runs/fourier_edge_enhanced/")
        print("- 推理结果: runs/inference_test/")
        print("- 模型权重: runs/fourier_edge_enhanced/yolov8_enhanced_demo/weights/")
    elif training_success:
        print("✅ 训练成功，推理测试失败")
    else:
        print("❌ 训练失败")
    
    print("\n💡 提示:")
    print("- 如需更长时间训练，增加epochs参数")
    print("- 如需使用自己的数据，修改data参数")
    print("- 如需调整增强效果，修改edge_weight和fourier_weight参数")
    print("=" * 60)
