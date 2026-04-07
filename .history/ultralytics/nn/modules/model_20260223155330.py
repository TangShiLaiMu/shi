import torch
from timm.models.resnet import resnet50d, resnet101d
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock
from torchvision.models.segmentation.deeplabv3 import ASPP
from .block import C2f
from ultralytics.nn.modules.network.Resnet import BasicBlock
from ultralytics.nn.modules.network.wider_resnet import wider_resnet38_a2
from ultralytics.nn.modules.my_functionals import GatedSpatialConv as gsc

import cv2
import numpy as np



def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p



def initialize_weights(*models):
   for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()

class RegularStream(nn.Module):
    def __init__(self, backbone_type='resnet50'):
        super().__init__()
        if backbone_type == 'resnet50':
            self.backbone = resnet50d(output_stride=8)
        else:
            self.backbone = resnet101d(output_stride=8)
        
        # 确保所有参数为FP32类型
        self.to(torch.float32)

    def forward(self, x):
        # 保存输入的原始数据类型
        input_dtype = x.dtype
        
        # 确保所有模型参数为FP32，这是关键
        for param in self.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        
        # 执行正常操作
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.act1(x)
        res0 = self.backbone.maxpool(x)

        res1 = self.backbone.layer1(res0)  # 通道数 256 (ResNet50)
        res2 = self.backbone.layer2(res1)  # 通道数 512
        res3 = self.backbone.layer3(res2)  # 通道数 1024
        res4 = self.backbone.layer4(res3)  # 通道数 2048

        return x, res1, res2, res3, res4


class ShapeStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.res2_conv = nn.Conv2d(512, 1, 1)
        self.res3_conv = nn.Conv2d(1024, 1, 1)
        self.res4_conv = nn.Conv2d(2048, 1, 1)
        
        # 使用自定义的简化BasicBlock（恢复inplace优化）
        self.res1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),  # ✅ 恢复inplace优化（Sigmoid无风险）
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64)
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),  # ✅ 恢复inplace优化
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32)
        )
        self.res3 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),  # ✅ 恢复inplace优化
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16)
        )
        
        self.res1_pre = nn.Conv2d(64, 32, 1)
        self.res2_pre = nn.Conv2d(32, 16, 1)
        self.res3_pre = nn.Conv2d(16, 8, 1)
        self.gate1 = GatedConv(32, 32)
        self.gate2 = GatedConv(16, 16)
        self.gate3 = GatedConv(8, 8)
        self.gate = nn.Conv2d(8, 1, 1, bias=False)
        self.fuse = nn.Conv2d(2, 1, 1, bias=False)
        
        # 确保所有参数为FP32类型
        self.to(torch.float32)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)):
            if hasattr(m, 'weight') and m.weight is not None:
                m.weight.data = m.weight.data.float()
            if hasattr(m, 'bias') and m.bias is not None:
                m.bias.data = m.bias.data.float()

    def forward(self, x, res2, res3, res4, grad):
        # 保存输入的原始数据类型
        input_dtype = x.dtype
        
        # 确保所有模型参数为FP32用于反向传播和优化，但对于前向传播，我们将使用输入的数据类型
        for param in self.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        
        # 设置所有BatchNorm层的参数类型
        self._set_bn_types(self, torch.float32)
        
        # 将所有输入转换为相同的数据类型
        x = x.to(dtype=input_dtype)
        res2 = res2.to(dtype=input_dtype)
        res3 = res3.to(dtype=input_dtype)
        res4 = res4.to(dtype=input_dtype)
        grad = grad.to(dtype=input_dtype)
        
        # 为前向传播准备卷积权重的副本，使其与输入数据类型匹配
        res2_conv_weight = self.res2_conv.weight.to(dtype=input_dtype)
        res3_conv_weight = self.res3_conv.weight.to(dtype=input_dtype)
        res4_conv_weight = self.res4_conv.weight.to(dtype=input_dtype)
        
        # 手动执行卷积以匹配数据类型
        res2_conv_out = F.conv2d(res2, res2_conv_weight, None, self.res2_conv.stride, 
                              self.res2_conv.padding, self.res2_conv.dilation, self.res2_conv.groups)
        res3_conv_out = F.conv2d(res3, res3_conv_weight, None, self.res3_conv.stride, 
                              self.res3_conv.padding, self.res3_conv.dilation, self.res3_conv.groups)
        res4_conv_out = F.conv2d(res4, res4_conv_weight, None, self.res4_conv.stride, 
                              self.res4_conv.padding, self.res4_conv.dilation, self.res4_conv.groups)
        
        size = grad.size()[-2:]
        x = F.interpolate(x, size, mode='bilinear', align_corners=True)
        res2 = F.interpolate(res2_conv_out, size, mode='bilinear', align_corners=True)
        res3 = F.interpolate(res3_conv_out, size, mode='bilinear', align_corners=True)
        res4 = F.interpolate(res4_conv_out, size, mode='bilinear', align_corners=True)

        gate1 = self.gate1(self.res1_pre(self.res1(x)), res2)
        gate2 = self.gate2(self.res2_pre(self.res2(gate1)), res3)
        gate3 = self.gate3(self.res3_pre(self.res3(gate2)), res4)
        
        # 确保gate权重匹配输入类型
        gate_weight = self.gate.weight.to(dtype=input_dtype)
        gate = torch.sigmoid(F.conv2d(gate3, gate_weight, None, self.gate.stride, 
                                    self.gate.padding, self.gate.dilation, self.gate.groups))
        
        # 进行特征融合
        combined = torch.cat((gate, grad), dim=1)
        
        # 确保self.fuse的权重也是正确的类型，与输入匹配
        fuse_weight = self.fuse.weight.to(dtype=input_dtype)
        
        feat = torch.sigmoid(F.conv2d(combined, fuse_weight, None, self.fuse.stride, 
                                    self.fuse.padding, self.fuse.dilation, self.fuse.groups))
        return gate, feat
    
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


class GatedConv(nn.Conv2d):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 1, bias=False)
        self.attention = nn.Sequential(
            nn.BatchNorm2d(in_channels + 1),
            nn.Conv2d(in_channels + 1, in_channels + 1, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels + 1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        # 确保所有参数为FP32类型
        self.weight.data = self.weight.data.float()
        for module in self.attention.modules():
            if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
                if hasattr(module, 'weight') and module.weight is not None:
                    module.weight.data = module.weight.data.float()
                if hasattr(module, 'bias') and module.bias is not None:
                    module.bias.data = module.bias.data.float()
                if hasattr(module, 'running_mean') and module.running_mean is not None:
                    module.running_mean = module.running_mean.float()
                if hasattr(module, 'running_var') and module.running_var is not None:
                    module.running_var = module.running_var.float()

    def forward(self, feat, gate):
        # 保存输入的原始数据类型
        input_dtype = feat.dtype
        
        # 设置所有BatchNorm层的参数类型
        self._set_bn_types(self, torch.float32)
        
        # 将输入保持原始类型，以便与混合精度训练兼容
        feat = feat.to(dtype=input_dtype)
        gate = gate.to(dtype=input_dtype)
        
        # 执行注意力计算
        combined = torch.cat((feat, gate), dim=1)
        attention = self.attention(combined)
        
        # 关键修改：改为将权重转换为输入的类型，而不是相反
        weight = self.weight.to(dtype=input_dtype)
        
        # 执行卷积操作 - 确保权重和输入类型一致
        out = F.conv2d(feat * (attention + 1), weight)
        return out
    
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


class FeatureFusion(nn.Module):
    def __init__(self, c1, scales, c2):
        """初始化 FeatureFusion 类，确保内部卷积层的输入通道数正确。

        Args:
            c1 (int): 输入通道数
            scales (tuple): 尺度参数
            c2 (int): 输出通道数
        """
        super().__init__()
        
        # 修改为动态输入通道数
        self.conv = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        
        # 确保所有参数为FP32类型
        self.to(torch.float32)

    def forward(self, res1, res4, shape_feat, fourier_feat=None):
        """前向传播，确保所有输入的通道数匹配。

        Args:
            res1 (Tensor): 来自Regular Stream的输出
            res4 (Tensor): 来自主干的输出
            shape_feat (Tensor): 来自Shape Stream的输出
            fourier_feat (Tensor, optional): 来自傅里叶处理器的增强特征

        Returns:
            Tensor: 融合后的特征
        """
        # 记录输入数据类型
        input_dtype = res1.dtype
        
        # 确保所有模型参数为FP32，这是关键
        for param in self.parameters():
            if param.requires_grad:
                param.data = param.data.float()
        
        # 设置BatchNorm的参数类型为FP32
        if hasattr(self.bn, 'running_mean') and self.bn.running_mean is not None:
            self.bn.running_mean = self.bn.running_mean.float()
        if hasattr(self.bn, 'running_var') and self.bn.running_var is not None:
            self.bn.running_var = self.bn.running_var.float()
        if hasattr(self.bn, 'weight') and self.bn.weight is not None:
            self.bn.weight.data = self.bn.weight.data.float()
        if hasattr(self.bn, 'bias') and self.bn.bias is not None:
            self.bn.bias.data = self.bn.bias.data.float()
        
        # 获取 res1 的空间尺寸
        target_size = res1.shape[2:]

        # 调整 res4 和 shape_feat 的尺寸以匹配 res1
        if res4.shape[2:] != target_size:
            res4 = F.interpolate(res4, size=target_size, mode='bilinear', align_corners=True)

        if shape_feat.shape[2:] != target_size:
            shape_feat = F.interpolate(shape_feat, size=target_size, mode='bilinear', align_corners=True)
        
        # 如果提供了 fourier_feat，将其对齐到相同空间尺寸
        tensors_to_cat = [res1, res4, shape_feat]
        if fourier_feat is not None:
            if fourier_feat.shape[2:] != target_size:
                fourier_feat = F.interpolate(fourier_feat, size=target_size, mode='bilinear', align_corners=True)
            tensors_to_cat.append(fourier_feat)

        # 确保拼接后的通道数与卷积层匹配
        x = torch.cat(tensors_to_cat, dim=1)
        
        # 为前向传播准备卷积权重的副本，使其与输入数据类型匹配
        conv_weight = self.conv.weight.to(dtype=input_dtype)
        
        # 手动执行卷积以匹配数据类型
        x = F.conv2d(x, conv_weight, None, self.conv.stride, 
                    self.conv.padding, self.conv.dilation, self.conv.groups)
        
        # 使用BatchNorm（保持FP32类型）
        x = self.bn(x)
        
        # 激活
        x = self.act(x)
        
        # 🔧 关键修复：限制输出范围，防止向下游传播大值
        # 这是防止特征爆炸的第二道防线（第一道在EdgeFusion）
        x = torch.clamp(x, min=-8.0, max=8.0)
        
        return x


class GatedSCNN(nn.Module):
    def __init__(self, backbone_type='resnet50', num_classes=2):
        super().__init__()

        self.regular_stream = RegularStream(backbone_type)
        self.shape_stream = ShapeStream()
        self.feature_fusion = FeatureFusion(2305, (12, 24, 36), 256)
        self.seg = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1, bias=False))

    def forward(self, x, grad): ###主门控网络的前向传播部分
        x, res1, res2, res3, res4 = self.regular_stream(x)##程序经由第110行进入第17行，即先进行主网络的前向传播过程
        gate, feat = self.shape_stream(x, res2, res3, res4, grad)  ##程序经111行进入第49行，即进行形状网络部分的前向传播过程
        out = self.feature_fusion(res1, res4, feat)  ##程序经112行进入第93行，即特征融合的前向传播过程
        seg = F.interpolate(self.seg(out), grad.size()[-2:], mode='bilinear', align_corners=False)  ###对输入进行线性插值
        # [B, N, H, W],[B, 1, H, W]
        return seg, gate
    



class GRAD(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 不需要其他卷积层，只用于Canny边缘检测

    def forward(self, x):
        # 获取输入尺寸和数据类型
        x_size = x.size()
        original_dtype = x.dtype
        original_device = x.device
        
        # 将输入转换为numpy数组进行处理
        im_arr = x.detach().cpu().numpy().transpose((0,2,3,1)).astype(np.uint8)
        
        # 创建存储Canny边缘检测结果的数组
        canny = np.zeros((x_size[0], 1, x_size[2], x_size[3]))
        
        # 对每个样本应用Canny边缘检测
        for i in range(x_size[0]):
            canny[i] = cv2.Canny(im_arr[i], 10, 100)
        
        # 将结果转回PyTorch张量，并移动到与输入相同的设备和数据类型
        canny = torch.from_numpy(canny).to(device=original_device).to(dtype=torch.float32)
        canny = canny / 255.0 
        
        # 确保与输入数据类型一致
        canny = canny.to(dtype=original_dtype)
        
        return canny







# class GRAD(nn.Module):
#     '''
#     Wide_resnet version of DeepLabV3
#     mod1
#     pool2
#     mod2 str2
#     pool3
#     mod3-7

#       structure: [3, 3, 6, 3, 1, 1]
#       channels = [(128, 128), (256, 256), (512, 512), (512, 1024), (512, 1024, 2048),
#                   (1024, 2048, 4096)]
#     '''

#     def __init__(self, num_classes, trunk=None, criterion=None):
        
#         super(GSCNN, self).__init__()
#         self.criterion = criterion
#         self.num_classes = num_classes

#         wide_resnet = wider_resnet38_a2(classes=1000, dilation=True)
#         wide_resnet = torch.nn.DataParallel(wide_resnet)
        
#         wide_resnet = wide_resnet.module
#         self.mod1 = wide_resnet.mod1
#         self.mod2 = wide_resnet.mod2
#         self.mod3 = wide_resnet.mod3
#         self.mod4 = wide_resnet.mod4
#         self.mod5 = wide_resnet.mod5
#         self.mod6 = wide_resnet.mod6
#         self.mod7 = wide_resnet.mod7
#         self.pool2 = wide_resnet.pool2
#         self.pool3 = wide_resnet.pool3
#         self.interpolate = F.interpolate
#         del wide_resnet

#         self.dsn1 = nn.Conv2d(64, 1, 1)
#         self.dsn3 = nn.Conv2d(256, 1, 1)
#         self.dsn4 = nn.Conv2d(512, 1, 1)
#         self.dsn7 = nn.Conv2d(4096, 1, 1)

#         #self.res1 = Resnet.BasicBlock(64, 64, stride=1, downsample=None)
#         self.res1 = BasicBlock(64, 32, stride=1, downsample=None)
#         self.d1 = nn.Conv2d(64, 32, 1)
#         #self.res2 = Resnet.BasicBlock(32, 32, stride=1, downsample=None)
#         self.res2 = BasicBlock(32, 32, stride=1, downsample=None)
#         self.d2 = nn.Conv2d(32, 16, 1)
#         #self.res3 = Resnet.BasicBlock(16, 16, stride=1, downsample=None)
#         self.res3 = BasicBlock(16, 16, stride=1, downsample=None)
#         self.d3 = nn.Conv2d(16, 8, 1)
#         self.fuse = nn.Conv2d(8, 1, kernel_size=1, padding=0, bias=False)

#         self.cw = nn.Conv2d(2, 1, kernel_size=1, padding=0, bias=False)

#         self.gate1 = gsc.GatedSpatialConv2d(32, 32)
#         self.gate2 = gsc.GatedSpatialConv2d(16, 16)
#         self.gate3 = gsc.GatedSpatialConv2d(8, 8)
         
   

#         self.bot_fine = nn.Conv2d(128, 48, kernel_size=1, bias=False)
#         self.bot_aspp = nn.Conv2d(1280 + 256, 256, kernel_size=1, bias=False)



#         self.sigmoid = nn.Sigmoid()
#         initialize_weights(self.final_seg)

#     def forward(self, inp, gts=None):

#         x_size = inp.size() 

#         # res 1
#         m1 = self.mod1(inp)

#         # res 2
#         m2 = self.mod2(self.pool2(m1))

#         # res 3+

#         m3 = self.mod3(self.pool3(m2))

#         # res 4-7
#         m4 = self.mod4(m3)
#         m5 = self.mod5(m4)
#         m6 = self.mod6(m5)
#         m7 = self.mod7(m6) 

#         s3 = F.interpolate(self.dsn3(m3), x_size[2:],
#                             mode='bilinear', align_corners=True)
#         s4 = F.interpolate(self.dsn4(m4), x_size[2:],
#                             mode='bilinear', align_corners=True)
#         s7 = F.interpolate(self.dsn7(m7), x_size[2:],
#                             mode='bilinear', align_corners=True)
        
#         m1f = F.interpolate(m1, x_size[2:], mode='bilinear', align_corners=True)

#         im_arr = inp.cpu().numpy().transpose((0,2,3,1)).astype(np.uint8)
#         canny = np.zeros((x_size[0], 1, x_size[2], x_size[3]))
#         for i in range(x_size[0]):
#             canny[i] = cv2.Canny(im_arr[i],10,100)
#         canny = torch.from_numpy(canny).cuda().float()

#         cs = self.res1(m1f)
#         cs = F.interpolate(cs, x_size[2:],
#                            mode='bilinear', align_corners=True)
#         cs = self.d1(cs)
#         cs = self.gate1(cs, s3)
#         cs = self.res2(cs)
#         cs = F.interpolate(cs, x_size[2:],
#                            mode='bilinear', align_corners=True)
#         cs = self.d2(cs)
#         cs = self.gate2(cs, s4)
#         cs = self.res3(cs)
#         cs = F.interpolate(cs, x_size[2:],
#                            mode='bilinear', align_corners=True)
#         cs = self.d3(cs)
#         cs = self.gate3(cs, s7)
#         cs = self.fuse(cs)
#         cs = F.interpolate(cs, x_size[2:],
#                            mode='bilinear', align_corners=True)
#         edge_out = self.sigmoid(cs)
#         cat = torch.cat((edge_out, canny), dim=1)
#         acts = self.cw(cat)
#         acts = self.sigmoid(acts)

#         return acts





class GSCNN(nn.Module):
    default_act = nn.SiLU()  # 添加默认激活函数

    def __init__(self, backbone_type='resnet50', num_classes=2):
        super().__init__()

        self.regular_stream = RegularStream(backbone_type) ###RegularStream是model程序中第9行定义的一个class类
        self.shape_stream = ShapeStream() ###ShapeStream是model第31行定义的一个class类
        self.feature_fusion = FeatureFusion(2305, (12, 24, 36), 256)  ###FeatureFusion是文章中所提到的特征融合class类，在第82行
        self.grad_module = GRAD(2305)
        
        # 分割头
        self.seg = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1, bias=False))

    def forward(self, x):
        # 主干特征提取
        x1 = self.regular_stream(x)
        
        # 计算梯度信息
        grad = self.grad_module(x)
        
        # 获取shape stream的特征
        gate, shape_feat = self.shape_stream(x1[0], x1[1], x1[2], x1[3], grad)
        
        # 特征融合
        out = self.feature_fusion(x1[0], x1[3], shape_feat)
        out = self.seg(out)
        out = F.interpolate(out, size=x1[0].shape[2:], mode='bilinear', align_corners=True)
        
        # 最终融合
        combined = torch.cat([x1[0], gate], dim=1)
        out = self.default_act(out)
        
        return out







# class GSCNN(nn.Module):
#     default_act = nn.SiLU()

#     def __init__(self, c1, c2, k=3, s=2, p=None, g=1, d=1, act=True):
#         super().__init__()
#         # 主干卷积层
#         self.conv1 = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
#         self.bn1 = nn.BatchNorm2d(c2)
#         self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        
#         # 边缘检测分支 - 保持与主干分支相同的步长和填充
#         self.edge_module = nn.Sequential(
#             nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False),
#             nn.BatchNorm2d(c2),
#             nn.ReLU(inplace=True)
#         )
        
#         # 特征融合层
#         self.fusion = nn.Sequential(
#             nn.Conv2d(c2 * 2, c2, 1, bias=False),
#             nn.BatchNorm2d(c2),
#             self.act
#         )
    
#     def forward(self, x):
#         # 主干特征提取
#         x1 = self.act(self.bn1(self.conv1(x)))
        
#         # 边缘检测分支
#         edge = self.edge_module(x)
        
#         # 特征融合
#         out = self.fusion(torch.cat([x1, edge], dim=1))
        
#         return out