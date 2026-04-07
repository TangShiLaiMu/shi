#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复版本的边缘增强训练测试
解决配置文件和参数传递问题
"""

from ultralytics import YOLO
import sys
from ultralytics.nn.modules.network.global_state import global_state
from pathlib import Path
import torch
import torch.nn.functional as F
import os
import traceback
import contextlib

print("=== 修复版本：傅里叶+边缘增强YOLO训练测试 ===")
print("- 解决配置文件问题")
print("- 简化参数传递")
print("- 稳定的训练流程")

def setup_fourier_edge_processing(trainer):
    """初始化傅里叶边缘特征处理器"""
    print("\n--- 初始化傅里叶边缘特征处理 ---")
    try:
        # 清理全局状态
        global_state.clear_all_features()
        print("[傅里叶边缘处理] 全局状态已清理")
        print("[傅里叶边缘处理] 准备使用边缘特征处理流程")
        
    except Exception as e:
        print(f"初始化过程中发生错误: {e}")
        traceback.print_exc()
    print("--- 傅里叶边缘特征处理初始化完成 ---")

def set_batch_info_for_fourier_processing(trainer):
    """设置批次信息"""
    try:
        if hasattr(trainer, 'batch') and trainer.batch is not None:
            batch_size = len(trainer.batch.get('im_file', []))
            global_state.store_feature('current_batch_size', batch_size)
            
    except Exception as e:
        print(f"[回调] set_batch_info_for_fourier_processing 错误: {e}")

def validate_labels_on_train_batch_start(trainer):
    """验证标签合法性"""
    try:
        # 简单的标签验证
        if hasattr(trainer, 'batch') and 'cls' in trainer.batch:
            cls = trainer.batch['cls']
            if cls.numel() > 0:
                max_cls = cls.max().item()
                if hasattr(trainer, 'model') and hasattr(trainer.model, 'nc'):
                    nc = trainer.model.nc
                    if max_cls >= nc:
                        print(f"[警告] 发现类别ID {max_cls} >= nc {nc}")
                        
    except Exception as e:
        print(f"[回调] validate_labels_on_train_batch_start 错误: {e}")

def log_fourier_processing_status(trainer, batch=None):
    """记录傅里叶边缘处理状态"""
    try:
        fourier_coeffs = global_state.get_feature('fourier_coeffs')
        edge_features = global_state.get_edge_features()
        
        if fourier_coeffs is not None:
            print(f"[傅里叶处理] 检测到 {len(fourier_coeffs)} 个傅里叶系数组")
        if edge_features is not None:
            print(f"[傅里叶处理] 边缘特征形状: {edge_features.shape}")
            
    except Exception as e:
        print(f"[回调] log_fourier_processing_status 错误: {e}")

def on_batch_end_clear(trainer):
    """批次结束后清理状态"""
    global_state.store_feature('current_batch_size', 0)
    global_state.store_feature('current_image_id', None)
    global_state.store_feature('fourier_coeffs', None)
    
    try:
        global_state.clear_edge_features()
    except Exception:
        pass

def main():
    """主训练函数"""
    # 配置参数
    model_config = "C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\cfg\models\v8\yolov8-EdgeAware.yaml"
    data_config = "dC:\Users\Administrator\Desktop\ultralytics-main\datasets\safe.yaml" 
    epochs = 3  # 减少轮数用于测试
    batch_size = 2
    
    print(f"\n=== 配置检查 ===")
    print(f"模型配置: {model_config}")
    print(f"数据配置: {data_config}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    
    # 检查并创建模型
    try:
        if os.path.exists(model_config):
            print(f"✅ 找到边缘增强配置文件")
            model = YOLO(model_config)
        else:
            print(f"⚠️  配置文件不存在，使用标准模型")
            model = YOLO('yolov8n.pt')
            
        print("✅ 模型创建成功")
        
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        return False
    
    # 检查数据集
    if not os.path.exists(data_config):
        print(f"⚠️  数据集配置不存在: {data_config}")
        data_config = "coco128.yaml"
        print(f"使用默认数据集: {data_config}")
    
    # 注册回调函数
    print(f"\n=== 注册回调函数 ===")
    try:
        model.add_callback('on_pretrain_routine_end', setup_fourier_edge_processing)
        model.add_callback('on_train_batch_start', set_batch_info_for_fourier_processing)
        model.add_callback('on_train_batch_start', validate_labels_on_train_batch_start)
        model.add_callback('on_val_batch_start', log_fourier_processing_status)
        model.add_callback('on_train_batch_end', on_batch_end_clear)
        model.add_callback('on_val_batch_end', on_batch_end_clear)
        print("✅ 所有回调函数注册成功")
        
    except Exception as e:
        print(f"❌ 回调函数注册失败: {e}")
        return False
    
    # 开始训练
    print(f"\n=== 开始训练 ===")
    try:
        # 使用字典方式传递参数，避免配置问题
        train_config = {
            'data': data_config,
            'epochs': epochs,
            'batch': batch_size,
            'device': '0' ,
            'workers': 2,
            'lr0': 0.01,
            'lrf': 0.01,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'project': 'runs/fixed_fourier_test',
            'name': 'edge_enhanced',
            'exist_ok': True,
            'verbose': True,
            'save': True,
            'plots': False,  # 禁用图表生成加速训练
            'val': True,
        }
        
        print("训练配置:")
        for key, value in train_config.items():
            print(f"  {key}: {value}")
        
        print(f"\n开始训练...")
        results = model.train(**train_config)
        
        print("=== 训练完成 ===")
        if results:
            print(f"训练结果: {type(results)}")
            if hasattr(results, 'results_dict'):
                print("关键指标:")
                for key, value in results.results_dict.items():
                    if isinstance(value, (int, float)):
                        print(f"  {key}: {value:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练过程中发生错误: {e}")
        traceback.print_exc()
        
        print(f"\n=== 错误分析和建议 ===")
        print("可能的解决方案:")
        print("1. 检查数据集路径和格式")
        print("2. 确保标签文件格式正确")
        print("3. 减少批次大小或图像尺寸")
        print("4. 检查GPU内存是否足够")
        print("5. 尝试使用CPU训练: device='cpu'")
        
        return False

if __name__ == "__main__":
    print("修复版本的边缘增强YOLO训练测试")
    print("解决配置文件和参数传递问题")
    print("=" * 60)
    
    # 环境检查
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA设备: {torch.cuda.get_device_name()}")
    
    # 执行训练
    success = main()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 训练测试完成！")
        print("📁 查看结果: runs/fixed_fourier_test/")
    else:
        print("❌ 训练测试失败")
        print("💡 请检查上面的错误信息和建议")
    
    print("=" * 60)
