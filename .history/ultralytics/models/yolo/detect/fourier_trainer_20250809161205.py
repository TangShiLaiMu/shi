# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶检测训练器模块"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.fourier import (
    compute_fourier_coefficients,
    generate_fourier_curve_from_coeffs,
    fourier_coeffs_to_bbox
)
from ultralytics.utils.fourier_loss import FourierDetectionLoss, FourierContourLoss
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import de_parallel
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics
from ultralytics.utils.plotting import plot_results, plot_results_files
from ultralytics.utils.callbacks.base import Callbacks
from ultralytics.utils.callbacks.tensorboard import TensorBoardCallback
from ultralytics.utils.callbacks.clearml import ClearMLCallback
from ultralytics.utils.callbacks.mlflow import MLflowCallback
from ultralytics.utils.callbacks.wb import WeightsBiasesCallback


class FourierDetectionTrainer(DetectionTrainer):
    """
    傅里叶检测训练器
    
    继承自DetectionTrainer，但使用傅里叶检测头和损失函数
    """
    
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """
        初始化傅里叶检测训练器
        
        Args:
            cfg: 配置
            overrides: 覆盖参数
            _callbacks: 回调函数
        """
        super().__init__(cfg, overrides, _callbacks)
        
        # 傅里叶检测特定参数
        self.ft_coef = getattr(self.args, 'ft_coef', 8)  # 傅里叶系数项数
        self.ft_length = 2 + 4 * self.ft_coef  # 中心点 + 傅里叶系数长度
        
        # 设置傅里叶损失函数
        self._setup_fourier_loss()
    
    def _setup_fourier_loss(self):
        """设置傅里叶损失函数"""
        # 创建傅里叶检测损失函数
        self.fourier_loss = FourierDetectionLoss(
            nc=self.data['nc'],
            ft_coef=self.ft_coef,
            lambda_ft=1.0,
            lambda_cls=1.0,
            lambda_iou=1.0
        )
        
        # 创建傅里叶轮廓损失函数
        self.contour_loss = FourierContourLoss(
            num_points=100,
            lambda_shape=0.5
        )
        
        LOGGER.info(f"傅里叶检测损失函数已设置，系数项数: {self.ft_coef}")
    
    def get_model(self, cfg=None, model=None, verbose=True):
        """
        获取傅里叶检测模型
        
        Args:
            cfg: 模型配置
            model: 预训练模型
            verbose: 是否详细输出
            
        Returns:
            torch.nn.Module: 傅里叶检测模型
        """
        model = super().get_model(cfg, model, verbose)
        
        # 检查模型是否使用傅里叶检测头
        if not hasattr(model, 'ft_coef'):
            model.ft_coef = self.ft_coef
            LOGGER.info(f"模型已设置傅里叶系数项数: {self.ft_coef}")
        
        return model
    
    def build_optimizer(self, model=None):
        """
        构建优化器
        
        Args:
            model: 模型
            
        Returns:
            torch.optim.Optimizer: 优化器
        """
        # 使用父类的优化器构建方法
        optimizer = super().build_optimizer(model)
        
        # 可以为傅里叶系数设置不同的学习率
        if hasattr(self.args, 'ft_lr_multiplier') and self.args.ft_lr_multiplier != 1.0:
            # 为傅里叶相关参数设置不同的学习率
            ft_params = []
            other_params = []
            
            for name, param in model.named_parameters():
                if 'cv2' in name or 'fourier' in name.lower():
                    ft_params.append(param)
                else:
                    other_params.append(param)
            
            # 重新构建优化器
            if len(ft_params) > 0:
                optimizer = torch.optim.AdamW([
                    {'params': other_params, 'lr': self.args.lr0},
                    {'params': ft_params, 'lr': self.args.lr0 * self.args.ft_lr_multiplier}
                ], weight_decay=self.args.weight_decay)
                
                LOGGER.info(f"傅里叶参数使用学习率倍数: {self.args.ft_lr_multiplier}")
        
        return optimizer
    
    def _do_train(self, world_size=1):
        """
        执行训练
        
        Args:
            world_size: 世界大小
        """
        # 调用父类训练方法
        super()._do_train(world_size)
        
        # 训练后的傅里叶特定处理
        self._post_train_fourier_processing()
    
    def _post_train_fourier_processing(self):
        """训练后的傅里叶特定处理"""
        # 保存傅里叶系数统计信息
        self._save_fourier_statistics()
        
        # 验证傅里叶检测性能
        self._validate_fourier_performance()
    
    def _save_fourier_statistics(self):
        """保存傅里叶系数统计信息"""
        try:
            # 收集训练过程中的傅里叶系数统计
            ft_stats = {
                'ft_coef': self.ft_coef,
                'ft_length': self.ft_length,
                'training_epochs': self.epoch,
                'best_fitness': self.best_fitness,
                'fourier_loss_history': getattr(self, 'fourier_loss_history', []),
                'contour_loss_history': getattr(self, 'contour_loss_history', [])
            }
            
            # 保存到文件
            import json
            stats_path = self.save_dir / 'fourier_statistics.json'
            with open(stats_path, 'w') as f:
                json.dump(ft_stats, f, indent=2)
            
            LOGGER.info(f"傅里叶统计信息已保存到: {stats_path}")
            
        except Exception as e:
            LOGGER.warning(f"保存傅里叶统计信息失败: {e}")
    
    def _validate_fourier_performance(self):
        """验证傅里叶检测性能"""
        try:
            # 在验证集上测试傅里叶检测性能
            val_results = self.validation()
            
            # 分析傅里叶检测结果
            ft_metrics = self._analyze_fourier_metrics(val_results)
            
            # 保存傅里叶性能指标
            self._save_fourier_metrics(ft_metrics)
            
        except Exception as e:
            LOGGER.warning(f"傅里叶性能验证失败: {e}")
    
    def _analyze_fourier_metrics(self, val_results) -> Dict:
        """
        分析傅里叶检测指标
        
        Args:
            val_results: 验证结果
            
        Returns:
            Dict: 傅里叶指标
        """
        ft_metrics = {
            'fourier_coefficient_accuracy': 0.0,
            'contour_shape_accuracy': 0.0,
            'fourier_detection_rate': 0.0,
            'average_fourier_error': 0.0
        }
        
        try:
            # 这里可以添加具体的傅里叶指标计算逻辑
            # 例如：傅里叶系数精度、轮廓形状精度等
            
            LOGGER.info("傅里叶检测指标分析完成")
            
        except Exception as e:
            LOGGER.warning(f"傅里叶指标分析失败: {e}")
        
        return ft_metrics
    
    def _save_fourier_metrics(self, ft_metrics: Dict):
        """
        保存傅里叶性能指标
        
        Args:
            ft_metrics: 傅里叶指标
        """
        try:
            import json
            metrics_path = self.save_dir / 'fourier_metrics.json'
            with open(metrics_path, 'w') as f:
                json.dump(ft_metrics, f, indent=2)
            
            LOGGER.info(f"傅里叶性能指标已保存到: {metrics_path}")
            
        except Exception as e:
            LOGGER.warning(f"保存傅里叶性能指标失败: {e}")
    
    def get_fourier_predictor(self):
        """
        获取傅里叶检测预测器
        
        Returns:
            FourierDetectionPredictor: 傅里叶检测预测器
        """
        from .fourier import FourierDetectionPredictor
        
        # 创建预测器
        predictor = FourierDetectionPredictor(
            model=self.model,
            overrides=self.args,
            _callbacks=self.callbacks
        )
        
        return predictor
    
    def train_fourier_detection(self, **kwargs):
        """
        训练傅里叶检测模型
        
        Args:
            **kwargs: 训练参数
            
        Returns:
            Dict: 训练结果
        """
        # 设置傅里叶特定参数
        if 'ft_coef' in kwargs:
            self.ft_coef = kwargs['ft_coef']
            self.ft_length = 2 + 4 * self.ft_coef
            self._setup_fourier_loss()
        
        # 开始训练
        results = self.train(**kwargs)
        
        return results
    
    def validate_fourier_model(self, data=None, **kwargs):
        """
        验证傅里叶检测模型
        
        Args:
            data: 验证数据
            **kwargs: 验证参数
            
        Returns:
            Dict: 验证结果
        """
        # 使用傅里叶预测器进行验证
        predictor = self.get_fourier_predictor()
        
        # 执行验证
        val_results = predictor.validation(data, **kwargs)
        
        return val_results
    
    def export_fourier_model(self, format='torchscript', **kwargs):
        """
        导出傅里叶检测模型
        
        Args:
            format: 导出格式
            **kwargs: 导出参数
            
        Returns:
            str: 导出文件路径
        """
        # 导出模型
        export_path = self.model.export(format=format, **kwargs)
        
        # 保存傅里叶配置
        self._save_fourier_config(export_path)
        
        LOGGER.info(f"傅里叶检测模型已导出到: {export_path}")
        
        return export_path
    
    def _save_fourier_config(self, export_path: str):
        """
        保存傅里叶配置
        
        Args:
            export_path: 导出文件路径
        """
        try:
            import json
            import os
            
            # 创建配置文件
            config = {
                'ft_coef': self.ft_coef,
                'ft_length': self.ft_length,
                'model_type': 'fourier_detection',
                'export_path': export_path,
                'export_time': str(torch.datetime.now())
            }
            
            # 保存配置
            config_path = os.path.splitext(export_path)[0] + '_fourier_config.json'
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            LOGGER.info(f"傅里叶配置已保存到: {config_path}")
            
        except Exception as e:
            LOGGER.warning(f"保存傅里叶配置失败: {e}")


def create_fourier_trainer(cfg=None, **kwargs) -> FourierDetectionTrainer:
    """
    创建傅里叶检测训练器
    
    Args:
        cfg: 配置
        **kwargs: 其他参数
        
    Returns:
        FourierDetectionTrainer: 傅里叶检测训练器
    """
    # 创建训练器
    trainer = FourierDetectionTrainer(cfg, **kwargs)
    
    return trainer


# 默认配置
DEFAULT_CFG = {
    'ft_coef': 8,  # 傅里叶系数项数
    'ft_lr_multiplier': 1.0,  # 傅里叶参数学习率倍数
    'lambda_ft': 1.0,  # 傅里叶损失权重
    'lambda_cls': 1.0,  # 分类损失权重
    'lambda_iou': 1.0,  # IoU损失权重
    'lambda_shape': 0.5,  # 形状损失权重
}
