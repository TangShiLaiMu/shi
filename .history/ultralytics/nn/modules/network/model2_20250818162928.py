import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from ultralytics.nn.modules.model import RegularStream, ShapeStream, FeatureFusion, GRAD, initialize_weights

    
    
class OptimizedGSCNN(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """初始化 OptimizedGSCNN 类，确保所有内部卷积层的输入通道数与 c1 匹配。

        Args:
            c1 (int): 输入通道数
            c2 (int): 输出通道数
            k (int): 卷积核大小
            s (int): 步幅
            p (int): 填充
            g (int): 组数
            d (int): 膨胀率
            act (bool|nn.Module): 激活函数
        """
        super().__init__()
        
        # 添加可视化相关属性
        self.vis_count = 0
        self.vis_interval = 100  # 每隔100个batch进行一次可视化
        
        # 创建可视化目录
        self.vis_dir = os.path.join(os.getcwd(), 'visualization_results')
        os.makedirs(self.vis_dir, exist_ok=True)
        print(f"可视化结果将保存在: {self.vis_dir}")
        
        self.conv = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=s, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        self.regular_stream = RegularStream()
        self.shape_stream = ShapeStream()
        
        # 在ResNet50中，res1的通道数为256，res4的通道数为2048，shape_feat的通道数为1
        # 这些值在forward中会被实际计算，但初始化时需要预设
        res1_channels = 256  # ResNet50的res1输出通道
        res4_channels = 2048  # ResNet50的res4输出通道
        shape_feat_channels = 1  # shape_stream输出通道
        
        # 特征融合的输入通道数为各特征通道之和
        fusion_channels = res1_channels + res4_channels + shape_feat_channels
        self.feature_fusion = FeatureFusion(fusion_channels, (12, 24, 36), c2)
        
        self.grad_module = GRAD(c1)
        
        self.seg_head = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, 2, kernel_size=1, bias=False)
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(c2 + 1, c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        
        initialize_weights(self)
        
        # 确保所有参数为FP32类型
        self.to(torch.float32)

    # def visualize_features(self, x, output, gate, seg_output, grad, save_path=None):
    #     """可视化特征图
    #     Args:
    #         x (torch.Tensor): 输入图像
    #         output (torch.Tensor): 最终输出
    #         gate (torch.Tensor): 门控注意力图
    #         seg_output (torch.Tensor): 分割输出
    #         grad (torch.Tensor): 边缘检测结果
    #         save_path (str, optional): 保存路径
    #     """
    #     def tensor_to_img(tensor):
    #         if len(tensor.shape) == 4:
    #             tensor = tensor[0]  # 取第一个batch
    #         if tensor.shape[0] == 1:
    #             tensor = tensor[0]  # 单通道
    #         else:
    #             tensor = tensor.mean(0)  # 多通道取平均
    #         img = tensor.detach().cpu().numpy()
    #         img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    #         return img

    #     # 创建图形
    #     fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
    #     # 可视化原始输入
    #     axes[0,0].imshow(tensor_to_img(x))
    #     axes[0,0].set_title('输入图像')
    #     axes[0,0].axis('off')
        
    #     # 可视化边缘检测结果
    #     axes[0,1].imshow(tensor_to_img(grad), cmap='gray')
    #     axes[0,1].set_title('边缘检测')
    #     axes[0,1].axis('off')
        
    #     # 可视化门控注意力图
    #     axes[0,2].imshow(tensor_to_img(gate), cmap='jet')
    #     axes[0,2].set_title('门控注意力')
    #     axes[0,2].axis('off')
        
    #     # 可视化分割输出
    #     seg_vis = F.softmax(seg_output, dim=1)[0,1].detach().cpu()
    #     axes[1,0].imshow(seg_vis, cmap='jet')
    #     axes[1,0].set_title('分割输出')
    #     axes[1,0].axis('off')
        
    #     # 可视化最终输出
    #     axes[1,1].imshow(tensor_to_img(output))
    #     axes[1,1].set_title('最终输出')
    #     axes[1,1].axis('off')
        
    #     # 可视化特征激活图
    #     feature_activation = torch.mean(output, dim=1, keepdim=True)
    #     axes[1,2].imshow(tensor_to_img(feature_activation), cmap='jet')
    #     axes[1,2].set_title('特征激活')
    #     axes[1,2].axis('off')
        
    #     plt.tight_layout()
        
    #     if save_path:
    #     # 确保保存目录存在
    #         save_dir = os.path.dirname(save_path)
    #         os.makedirs(save_dir, exist_ok=True)
        
    #         try:
    #             plt.savefig(save_path)
    #             print(f"成功保存可视化结果到: {save_path}")
    #         except Exception as e:
    #             print(f"保存可视化结果时出错: {e}")
    #         finally:
    #             plt.close(fig)  # 确保图形被关闭
    #     else:
    #         plt.show()
    #         plt.close(fig)

    def _set_bn_types(self, module, dtype):
        """递归设置所有BatchNorm层的参数类型"""
        for child in module.modules():
            if isinstance(child, nn.BatchNorm2d):
                if hasattr(child, 'running_mean') and child.running_mean is not None:
                    child.running_mean = child.running_mean.to(dtype)
                if hasattr(child, 'running_var') and child.running_var is not None:
                    child.running_var = child.running_var.to(dtype)
                if hasattr(child, 'weight') and child.weight is not None:
                    child.weight.data = child.weight.data.to(dtype)
                if hasattr(child, 'bias') and child.bias is not None:
                    child.bias.data = child.bias.data.to(dtype)

    def forward(self, x):
        # 保存输入的原始类型
        original_dtype = x.dtype
        
        # 确保所有模型参数为FP32（用于梯度和优化器）
        for param in self.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        
        # 设置所有BatchNorm层的参数类型为float32
        self._set_bn_types(self, torch.float32)
        
        # 前向传播中，让卷积层匹配输入类型
        # 我们会保持原始权重为FP32，但在前向传播时复制一份转为输入类型
        
        # 主干特征提取 - 使用Sequential无法直接修改权重类型，所以我们暂时保持不变
        x_conv = self.conv(x)
        
        # 获取Regular Stream特征
        reg_feat, res1, res2, res3, res4 = self.regular_stream(x)
        
        # 计算梯度信息
        grad = self.grad_module(x)
        
        # 获取Shape Stream特征
        gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)
        
        shape_feat = F.interpolate(shape_feat, size=res1.size()[2:], mode='bilinear', align_corners=True)

        # 验证特征通道数与初始化时的预设值一致
        expected_channels = 256 + 2048 + 1  # 预期的通道总数
        actual_channels = res1.size(1) + res4.size(1) + shape_feat.size(1)  # 实际的通道总数
        assert expected_channels == actual_channels, f"特征通道数不匹配！预期:{expected_channels}，实际:{actual_channels}"

        # 特征融合
        fused_feat = self.feature_fusion(res1, res4, shape_feat)
        
        # 清理不需要的中间变量
        del shape_feat
        torch.cuda.empty_cache()
        
        # 使用seg_head - Sequential无法直接修改权重类型
        seg_output = self.seg_head(fused_feat)
        seg_output = F.interpolate(seg_output, size=x_conv.size()[2:], mode='bilinear', align_corners=True)
        
        # 最终融合
        # 将gate调整为与x_conv相同的空间尺寸
        gate_resized = F.interpolate(gate, size=x_conv.size()[2:], mode='bilinear', align_corners=True)
        
        # 确保数据类型一致
        gate_resized = gate_resized.to(dtype=x_conv.dtype)
        
        combined = torch.cat([x_conv, gate_resized], dim=1)
        
        # 清理不需要的中间变量
        del gate_resized
        torch.cuda.empty_cache()
        
        # 使用fusion - Sequential无法直接修改权重类型
        output = self.fusion(combined)
        
        # 清理最后的中间变量
        del combined
        torch.cuda.empty_cache()
        
        # 可视化逻辑
        # if self.training:
        #     # 每隔vis_interval个batch进行一次可视化
        #     if self.vis_count % self.vis_interval == 0:
        #         save_name = f'train_batch_{self.vis_count:06d}.png'
        #         save_path = os.path.join(self.vis_dir, save_name)
        #         print(f"正在保存第 {self.vis_count} 个batch的可视化结果...")
        #         self.visualize_features(x, output, gate, seg_output, grad, save_path)
        #     self.vis_count += 1
        # else:
        #     # 推理时的可视化
        #     save_name = f'inference_{self.vis_count:06d}.png'
        #     save_path = os.path.join(self.vis_dir, save_name)
        #     print(f"正在保存推理结果的可视化...")
        #     self.visualize_features(x, output, gate, seg_output, grad, save_path)
        #     self.vis_count += 1
        
        # 确保输出的数据类型与输入一致
        output = output.to(dtype=original_dtype)
        return output