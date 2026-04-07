"""
逻辑漏洞修复模块
解决边缘特征处理中的关键问题
"""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple
from ultralytics.nn.modules.network.global_state import global_state


class EdgeFeatureValidator:
    """边缘特征验证器 - 确保特征质量和一致性"""
    
    @staticmethod
    def validate_edge_features(features: Optional[torch.Tensor]) -> bool:
        """
        验证边缘特征是否有效
        
        Args:
            features: 边缘特征张量
            
        Returns:
            bool: 特征是否有效
        """
        if features is None:
            return False
        
        if not isinstance(features, torch.Tensor):
            return False
        
        if features.numel() == 0:
            return False
        
        # 检查是否有NaN或Inf
        if torch.isnan(features).any() or torch.isinf(features).any():
            print("[EdgeFeatureValidator] 警告: 检测到NaN或Inf值")
            return False
        
        # 检查特征幅度
        magnitude = torch.norm(features).item()
        if magnitude < 1e-8:
            print(f"[EdgeFeatureValidator] 警告: 特征幅度过小 ({magnitude:.2e})")
            return False
        
        if magnitude > 1e6:
            print(f"[EdgeFeatureValidator] 警告: 特征幅度过大 ({magnitude:.2e})")
            return False
        
        return True
    
    @staticmethod
    def sanitize_features(features: torch.Tensor) -> torch.Tensor:
        """
        清理和标准化特征
        
        Args:
            features: 输入特征
            
        Returns:
            torch.Tensor: 清理后的特征
        """
        # 替换NaN和Inf
        features = torch.where(torch.isnan(features), torch.zeros_like(features), features)
        features = torch.where(torch.isinf(features), torch.zeros_like(features), features)
        
        # 幅度限制
        magnitude = torch.norm(features)
        if magnitude > 1e3:
            features = features / magnitude * 1e3
        
        return features


class GlobalStateManager:
    """全局状态管理器 - 改进的状态管理逻辑"""
    
    def __init__(self):
        self.feature_buffer = {}
        self.validation_enabled = True
    
    def store_edge_features(self, features: torch.Tensor, validate: bool = True):
        """
        安全存储边缘特征
        
        Args:
            features: 边缘特征
            validate: 是否进行验证
        """
        if validate and self.validation_enabled:
            if not EdgeFeatureValidator.validate_edge_features(features):
                print("[GlobalStateManager] 特征验证失败，不存储")
                return False
            
            features = EdgeFeatureValidator.sanitize_features(features)
        
        try:
            global_state.set_edge_features(features.detach().clone())
            print(f"[GlobalStateManager] 成功存储边缘特征: {features.shape}")
            return True
        except Exception as e:
            print(f"[GlobalStateManager] 存储失败: {e}")
            return False
    
    def get_edge_features(self, validate: bool = True) -> Optional[torch.Tensor]:
        """
        安全获取边缘特征
        
        Args:
            validate: 是否进行验证
            
        Returns:
            torch.Tensor or None: 边缘特征
        """
        try:
            features = global_state.get_edge_features()
            
            if validate and self.validation_enabled:
                if not EdgeFeatureValidator.validate_edge_features(features):
                    return None
            
            return features
        except Exception as e:
            print(f"[GlobalStateManager] 获取失败: {e}")
            return None


class FeatureFusionFixer:
    """特征融合修复器 - 解决融合过程中的问题"""
    
    @staticmethod
    def safe_interpolate(features: torch.Tensor, target_size: Tuple[int, int], 
                        mode: str = 'bilinear') -> torch.Tensor:
        """
        安全的特征插值
        
        Args:
            features: 输入特征
            target_size: 目标尺寸
            mode: 插值模式
            
        Returns:
            torch.Tensor: 插值后的特征
        """
        try:
            if features.shape[-2:] == target_size:
                return features
            
            # 检查输入有效性
            if features.numel() == 0:
                return torch.zeros(features.shape[:-2] + target_size, 
                                 device=features.device, dtype=features.dtype)
            
            # 执行插值
            interpolated = torch.nn.functional.interpolate(
                features, size=target_size, mode=mode, align_corners=True
            )
            
            return interpolated
            
        except Exception as e:
            print(f"[FeatureFusionFixer] 插值失败: {e}")
            # 返回零特征作为备选
            return torch.zeros(features.shape[:-2] + target_size, 
                             device=features.device, dtype=features.dtype)
    
    @staticmethod
    def adaptive_fusion(x: torch.Tensor, edge_features: torch.Tensor, 
                       fusion_weight: float = 0.3) -> torch.Tensor:
        """
        自适应特征融合
        
        Args:
            x: 主特征
            edge_features: 边缘特征
            fusion_weight: 融合权重
            
        Returns:
            torch.Tensor: 融合后的特征
        """
        try:
            # 尺寸匹配
            if edge_features.shape[-2:] != x.shape[-2:]:
                edge_features = FeatureFusionFixer.safe_interpolate(
                    edge_features, x.shape[-2:]
                )
            
            # 通道匹配
            if edge_features.shape[1] != x.shape[1]:
                # 使用自适应平均池化调整通道数
                if edge_features.shape[1] > x.shape[1]:
                    edge_features = torch.nn.functional.adaptive_avg_pool2d(
                        edge_features.mean(dim=1, keepdim=True).expand(-1, x.shape[1], -1, -1),
                        x.shape[-2:]
                    )
                else:
                    edge_features = edge_features.expand(-1, x.shape[1], -1, -1)
            
            # 自适应权重调整
            edge_magnitude = torch.norm(edge_features).item()
            x_magnitude = torch.norm(x).item()
            
            if edge_magnitude > 0 and x_magnitude > 0:
                # 根据特征强度调整融合权重
                adaptive_weight = min(fusion_weight * (edge_magnitude / x_magnitude), 0.8)
            else:
                adaptive_weight = 0.0
            
            # 执行融合
            fused = (1 - adaptive_weight) * x + adaptive_weight * edge_features
            
            return fused
            
        except Exception as e:
            print(f"[FeatureFusionFixer] 融合失败: {e}")
            return x


class TrainingLoopIntegrator:
    """训练循环集成器 - 确保边缘特征在训练中正确使用"""
    
    def __init__(self):
        self.state_manager = GlobalStateManager()
        self.loss_history = {'edge': [], 'fourier': []}
    
    def pre_forward_hook(self, batch_data: dict):
        """前向传播前的钩子函数"""
        # 清理全局状态
        global_state.clear_edge_features()
        
        # 如果有边界框数据，存储到全局状态
        if 'edge_bboxes' in batch_data:
            global_state.store_feature('current_batch_norm_bboxes', batch_data['edge_bboxes'])
    
    def post_forward_hook(self, model_output, batch_data: dict):
        """前向传播后的钩子函数"""
        # 验证边缘特征是否正确生成
        edge_features = self.state_manager.get_edge_features()
        if edge_features is not None:
            print(f"[TrainingLoopIntegrator] 边缘特征生成成功: {edge_features.shape}")
        else:
            print("[TrainingLoopIntegrator] 警告: 未生成边缘特征")
    
    def loss_computation_hook(self, loss_dict: dict, epoch: int):
        """损失计算钩子函数"""
        # 记录损失历史
        if 'edge_loss' in loss_dict:
            self.loss_history['edge'].append(loss_dict['edge_loss'].item())
        if 'fourier_loss' in loss_dict:
            self.loss_history['fourier'].append(loss_dict['fourier_loss'].item())
        
        # 每50个epoch输出统计信息
        if epoch % 50 == 0 and len(self.loss_history['edge']) > 0:
            avg_edge_loss = sum(self.loss_history['edge'][-50:]) / min(50, len(self.loss_history['edge']))
            print(f"[TrainingLoopIntegrator] Epoch {epoch}, 平均边缘损失: {avg_edge_loss:.6f}")


# 全局实例
global_state_manager = GlobalStateManager()
training_integrator = TrainingLoopIntegrator()


def apply_logic_fixes():
    """应用所有逻辑修复"""
    print("[LogicFixes] 应用边缘特征处理逻辑修复")
    
    # 启用验证
    global_state_manager.validation_enabled = True
    
    # 清理全局状态
    global_state.clear()
    
    print("[LogicFixes] 逻辑修复应用完成")


def get_fixed_components():
    """获取修复后的组件"""
    return {
        'state_manager': global_state_manager,
        'training_integrator': training_integrator,
        'validator': EdgeFeatureValidator,
        'fusion_fixer': FeatureFusionFixer
    }
