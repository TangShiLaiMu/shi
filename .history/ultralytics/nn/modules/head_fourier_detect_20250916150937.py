# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
YOLOv8 傅立叶检测头模块

基于 YOLOv5 FTInfer 设计，但适配 YOLOv8 无锚点架构
专门用于预测傅立叶系数和中心偏移
"""

import torch
import torch.nn as nn
from ultralytics.utils.tal import dist2bbox, make_anchors


class FourierDetect(nn.Module):
    """
    YOLOv8 傅立叶检测头
    
    专门用于预测傅立叶系数，配合 FourierFittingLayer 使用
    输出格式：[中心偏移(2) + 傅立叶系数(4*ft_coef)]
    """
    
    dynamic = False  # 强制重建网格
    export = False   # 导出模式
    shape = None     # 输入形状
    
    def __init__(self, nc=3, ft_coef=8, lamda=1.2, d0=0.22, ec=0.3, ch=(), inplace=True):
        """
        初始化傅立叶检测头
        
        Args:
            nc: 类别数（暂不使用，保持接口一致）
            ft_coef: 傅立叶系数项数，每项包含4个值
            lamda: 傅立叶约束参数
            d0: 傅立叶约束参数  
            ec: 系数缩放基线
            ch: 每个检测层的输入通道数
            inplace: 是否使用原地操作
        """
        super().__init__()
        
        self.nc = nc  # 类别数
        self.ft_coef = ft_coef  # 傅立叶系数项数
        self.ft_length = 2 + 4 * ft_coef  # 输出长度：中心偏移(2) + 系数(4*ft_coef)
        self.nl = len(ch)  # 检测层数
        self.reg_max = 0  # 不使用DFL，设为0
        
        # 超参数存储
        self.lamda = lamda
        self.d0 = d0
        self.ec = ec
        self.inplace = inplace
        
        # 为每个检测层创建卷积，输出傅立叶相关参数
        self.cv1 = nn.ModuleList(nn.Conv2d(x, self.ft_length, 1) for x in ch)
        
        # 系数缩放向量（可选）
        self.cm = None
        
        # 推理时的网格和步长（兼容标准检测头）
        self.anchors = torch.empty(0)  # 初始化
        self.strides = torch.empty(0)  # 初始化  
        self.stride = torch.tensor([8., 16., 32.])  # 默认步长，与标准检测头一致
        self.dynamic = False  # 强制重建网格
        self.shape = None  # 输入形状缓存
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用正态分布初始化
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 来自backbone的特征列表 [P3, P4, P5]
            
        Returns:
            训练模式: 原始预测列表
            推理模式: (解码后的输出, 原始预测)
        """
        if not isinstance(x, (list, tuple)):
            x = [x]
            
        shape = x[0].shape  # BCHW
        for i in range(self.nl):
            # 预测傅立叶参数：[中心偏移(2) + 系数(4*ft_coef)]
            x[i] = self.cv1[i](x[i])  # [B, ft_length, H, W]
            
            if shape != x[i].shape:
                # 如果形状改变，更新anchors和strides
                anchors, stride_tensors = make_anchors(x, self.strides, 0.5)
                self.anchors = anchors
                self.stride_tensors = stride_tensors
        
        if self.training:
            return x  # 训练时返回原始预测
        
        # 推理时解码
        return self.decode(x)
    
    def decode(self, x):
        """
        解码傅立叶预测
        
        Args:
            x: 原始预测列表
            
        Returns:
            (解码后的输出, 原始预测)
        """
        z = []  # 推理输出
        
        for i in range(self.nl):
            b, _, h, w = x[i].shape
            # 重新排列维度：[B, ft_length, H, W] -> [B, H, W, ft_length]
            pred = x[i].permute(0, 2, 3, 1).contiguous()  # [B, H, W, ft_length]
            pred = pred.view(b, h * w, self.ft_length)  # [B, HW, ft_length]
            
            if i < len(self.strides):
                # 解码中心偏移量到像素坐标
                # 获取网格中心坐标
                if hasattr(self, 'anchors') and len(self.anchors) > i:
                    anchors = self.anchors[i]
                else:
                    anchors, _ = make_anchors([x[i]], self.strides[i:i+1], 0.5)
                    if not hasattr(self, 'anchors'):
                        self.anchors = []
                    while len(self.anchors) <= i:
                        self.anchors.append(None)
                    self.anchors[i] = anchors
                center_offset = pred[..., :2]  # [B, HW, 2] 
                
                # 将相对偏移转换为绝对像素坐标
                if len(anchors.shape) == 2:
                    anchors = anchors.unsqueeze(0).expand(b, -1, -1)
                center_xy = anchors + center_offset  # [B, HW, 2]
                
                # 处理傅立叶系数
                fourier_coef = pred[..., 2:]  # [B, HW, 4*ft_coef]
                
                # 可选的系数缩放
                if self.cm is not None:
                    # 重新组织为 [B, HW, ft_coef, 4] 进行逐组缩放
                    coef_reshaped = fourier_coef.view(b, h * w, self.ft_coef, 4)
                    scale = (self.ec + self.cm.view(1, 1, -1, 1))  # [1, 1, ft_coef, 1]
                    coef_scaled = coef_reshaped * scale
                    fourier_coef = coef_scaled.view(b, h * w, -1)  # 还原形状
                
                # 组合输出：[中心坐标, 傅立叶系数]
                decoded = torch.cat([center_xy, fourier_coef], -1)  # [B, HW, 2+4*ft_coef]
                z.append(decoded.view(b, h, w, -1))
            else:
                # 如果没有对应的stride信息，直接使用原始预测
                z.append(pred.view(b, h, w, -1))
        
        return z, x  # 返回解码结果和原始预测
    
    def bias_init(self):
        """初始化偏置，类似于标准检测头"""
        for cv in self.cv1:
            b = cv.bias.view(-1)
            # 对中心偏移的偏置进行特殊初始化
            b[:2].data.fill_(0.0)  # 中心偏移初始化为0
            # 傅立叶系数部分保持小的随机值
            if len(b) > 2:
                b[2:].data.fill_(0.01)


class FourierPostProcessor(nn.Module):
    """
    傅立叶后处理器
    
    将傅立叶系数转换为实际的几何形状
    """
    
    def __init__(self, ft_coef=8):
        super().__init__()
        self.ft_coef = ft_coef
    
    def forward(self, fourier_pred):
        """
        处理傅立叶预测，重建形状轮廓
        
        Args:
            fourier_pred: 傅立叶检测头的输出 [B, HW, 2+4*ft_coef]
            
        Returns:
            重建的形状信息
        """
        if not isinstance(fourier_pred, (list, tuple)):
            fourier_pred = [fourier_pred]
        
        results = []
        for pred in fourier_pred:
            b, hw, channels = pred.shape
            
            # 分离中心和系数
            centers = pred[..., :2]  # [B, HW, 2]
            coefficients = pred[..., 2:].view(b, hw, self.ft_coef, 4)  # [B, HW, ft_coef, 4]
            
            # 这里可以添加傅立叶级数重建的逻辑
            # 目前暂时保持原格式输出
            results.append({
                'centers': centers,
                'coefficients': coefficients,
                'raw_pred': pred
            })
        
        return results


# 全局状态管理
global_fourier_state = {
    'fourier_features': None,
    'current_batch_size': 0,
}

def set_fourier_features(features, batch_size):
    """设置全局傅立叶特征"""
    global global_fourier_state
    global_fourier_state['fourier_features'] = features
    global_fourier_state['current_batch_size'] = batch_size

def get_fourier_features():
    """获取全局傅立叶特征"""
    return global_fourier_state.get('fourier_features', None)

def clear_fourier_features():
    """清除全局傅立叶特征"""
    global_fourier_state['fourier_features'] = None
    global_fourier_state['current_batch_size'] = 0
