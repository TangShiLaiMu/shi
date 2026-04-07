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
        self.conv = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=s, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        self.regular_stream = RegularStream()
        self.shape_stream = ShapeStream()
        self.feature_fusion = FeatureFusion(c1, (12, 24, 36), c2)
        self.grad_module = GRAD(c1)
        
        self.seg_head = nn.Sequential(
            nn.Conv2d(c2 + 48, c2, kernel_size=3, padding=1, bias=False),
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

    def forward(self, x):
        # 主干特征提取
        x_conv = self.conv(x)
        
        # 获取Regular Stream特征
        reg_feat, res1, res2, res3, res4 = self.regular_stream(x)
        
        # 计算梯度信息
        grad = self.grad_module(x)
        
        # 获取Shape Stream特征
        gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)
        
        # 特征融合
        fused_feat = self.feature_fusion(res1, res4, shape_feat)
        seg_output = self.seg_head(fused_feat)
        seg_output = F.interpolate(seg_output, size=x_conv.size()[2:], mode='bilinear', align_corners=True)
        
        # 最终融合
        combined = torch.cat([x_conv, gate], dim=1)
        output = self.fusion(combined)
        
        return output 