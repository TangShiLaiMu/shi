"""
Copyright (C) 2019 NVIDIA Corporation.  All rights reserved.
Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
"""

import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式API
import numpy as np  # 导入数值计算库

def calc_pad_same(in_siz, out_siz, stride, ksize):
    """计算same padding的宽度"""
    # 根据输入尺寸、输出尺寸、步长和卷积核大小计算padding值
    return (out_siz - 1) * stride + ksize - in_siz

def conv2d_same(input, kernel, groups, bias=None, stride=1, padding=0, dilation=1):
    """实现same padding卷积操作"""
    n, c, h, w = input.shape  # 获取输入张量的维度
    kout, ki_c_g, kh, kw = kernel.shape  # 获取卷积核的维度
    
    # 计算水平和垂直方向的padding值
    pw = calc_pad_same(w, w, 1, kw)
    ph = calc_pad_same(h, h, 1, kh)
    
    # 将padding值平均分配到两侧
    pw_l = pw // 2  # 左侧padding
    pw_r = pw - pw_l  # 右侧padding
    ph_t = ph // 2  # 顶部padding
    ph_b = ph - ph_t  # 底部padding

    # 对输入进行padding
    input_ = F.pad(input, (pw_l, pw_r, ph_t, ph_b))
    # 执行卷积操作
    result = F.conv2d(input_, kernel, bias=bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    # 确保输出尺寸与输入尺寸相同
    assert result.shape == input.shape
    return result

def gradient_central_diff(input, cuda):
    """计算中心差分梯度"""
    # 定义水平方向的差分核
    kernel = [[1, 0, -1]]
    # 创建并调整卷积核
    kernel_t = 0.5 * torch.Tensor(kernel) * -1.  # PyTorch实现的是相关而不是卷积，所以需要取反
    
    # 根据cuda参数决定是否将核转移到GPU
    if type(cuda) is int:
        if cuda != -1:
            kernel_t = kernel_t.cuda(device=cuda)
    else:
        if cuda is True:
            kernel_t = kernel_t.cuda()
            
    n, c, h, w = input.shape  # 获取输入张量的维度

    # 计算x和y方向的梯度
    x = conv2d_same(input, kernel_t.unsqueeze(0).unsqueeze(0).repeat([c, 1, 1, 1]), c)
    y = conv2d_same(input, kernel_t.t().unsqueeze(0).unsqueeze(0).repeat([c, 1, 1, 1]), c)
    return x, y

def numerical_gradients_2d(input, cuda=False):
    """计算2D数值梯度"""
    n, c, h, w = input.shape  # 获取输入张量的维度
    # 确保输入高度和宽度大于1
    assert h > 1 and w > 1
    # 计算x和y方向的梯度
    x, y = gradient_central_diff(input, cuda)
    return x, y

def compute_grad_mag(E, cuda=False):
    """计算梯度幅值"""
    # 计算x和y方向的梯度
    Ox, Oy = numerical_gradients_2d(E, cuda)
    # 计算梯度幅值，添加小量防止除零
    mag = torch.sqrt(torch.mul(Ox,Ox) + torch.mul(Oy,Oy) + 1e-6)
    # 归一化梯度幅值
    mag = mag / mag.max()
    return mag

class EdgeLoss(nn.Module):
    """边缘检测损失函数"""
    def __init__(self, cuda=False, edge_weight=1.0):
        """初始化边缘损失函数"""
        super(EdgeLoss, self).__init__()  # 调用父类初始化
        self._cuda = cuda  # 是否使用CUDA
        self.edge_weight = edge_weight  # 边缘损失权重
        self.bce = nn.BCEWithLogitsLoss()  # 二元交叉熵损失函数
        
    def bce2d(self, input, target):
        """计算带类别平衡的2D二元交叉熵损失"""
        n, c, h, w = input.size()  # 获取输入张量维度
    
        # 重塑输入和目标张量
        log_p = input.transpose(1, 2).transpose(2, 3).contiguous().view(1, -1)
        target_t = target.transpose(1, 2).transpose(2, 3).contiguous().view(1, -1)
        target_trans = target_t.clone()  # 克隆目标张量

        # 创建正样本、负样本和忽略样本的索引
        pos_index = (target_t == 1)
        neg_index = (target_t == 0)
        ignore_index = (target_t > 1)

        # 处理目标值
        target_trans[pos_index] = 1
        target_trans[neg_index] = 0

        # 将索引转换为numpy数组
        pos_index = pos_index.data.cpu().numpy().astype(bool)
        neg_index = neg_index.data.cpu().numpy().astype(bool)
        ignore_index = ignore_index.data.cpu().numpy().astype(bool)

        # 创建权重张量
        weight = torch.Tensor(log_p.size()).fill_(0)
        weight = weight.numpy()
        
        # 计算正负样本数量
        pos_num = pos_index.sum()
        neg_num = neg_index.sum()
        sum_num = pos_num + neg_num
        
        # 设置正负样本的权重
        weight[pos_index] = neg_num*1.0 / sum_num
        weight[neg_index] = pos_num*1.0 / sum_num

        # 忽略样本的权重设为0
        weight[ignore_index] = 0

        # 将权重转换回PyTorch张量并移至GPU
        weight = torch.from_numpy(weight)
        weight = weight.cuda()
        
        # 计算加权二元交叉熵损失
        loss = F.binary_cross_entropy_with_logits(log_p, target_t, weight, size_average=True)
        return loss

    def forward(self, edge_preds, edge_targets):
        """计算边缘检测损失
        
        Args:
            edge_preds (torch.Tensor): 预测的边缘图
            edge_targets (torch.Tensor): 目标边缘图（二值图）
        """
        # 计算基础边缘损失（权重从20降低到1.0）
        edge_loss = self.edge_weight * self.bce2d(edge_preds, edge_targets)
        
        # 计算预测和目标的梯度幅值
        pred_grad = compute_grad_mag(edge_preds, cuda=self._cuda)
        target_grad = compute_grad_mag(edge_targets, cuda=self._cuda)
        
        # 计算梯度幅值损失
        grad_loss = F.l1_loss(pred_grad, target_grad)
        
        # 计算总损失（基础边缘损失 + 0.5 * 梯度幅值损失）
        total_loss = edge_loss + 0.5 * grad_loss
        
        return total_loss