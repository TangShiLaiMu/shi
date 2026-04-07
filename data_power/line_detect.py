class EdgeAwareDetect(nn.Module):
    """边缘感知的YOLOv8检测头，融合边缘信息提高遮挡目标检测能力。"""
    
    dynamic = False  # 强制网格重建
    export = False   # 导出模式
    shape = None
    anchors = torch.empty(0)  # 初始化
    strides = torch.empty(0)  # 初始化

    def __init__(self, nc=80, ch=()):
        """初始化边缘感知检测头"""
        super().__init__()
        self.nc = nc  # 类别数
        self.nl = len(ch)  # 检测层数量
        self.reg_max = 16  # DFL通道数
        self.no = nc + self.reg_max * 4  # 每个锚点的输出数量
        self.stride = torch.zeros(self.nl)  # 步长计算
        
        # 通道计算
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        
        # 创建边缘感知模块 - 使用已有的GRAD模块
        self.edge_module = nn.ModuleList(GRAD(c) for c in ch)
        
        # 边缘特征融合层 - 将边缘特征与原始特征融合
        self.edge_fusion = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(ch[i] + 1, ch[i], 1, bias=False),
                nn.BatchNorm2d(ch[i]),
                nn.SiLU()
            ) for i in range(self.nl)
        )
        
        # 回归分支 - 用于预测边界框
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        
        # 分类分支 - 用于预测类别，增加边缘特征通道
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        
        # 边缘特征增强分支 - 增强边缘特征在分类中的作用
        self.edge_enhance = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.SiLU(),
                nn.Conv2d(16, c3, 1)
            ) for _ in range(self.nl)
        )
        
        # 分布式焦点损失
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """边缘感知的前向传播"""
        # 保存原始特征用于边缘检测
        x_orig = [xi.clone() for xi in x]
        
        # 提取边缘特征
        edge_maps = [self.edge_module[i](x_orig[i]) for i in range(self.nl)]
        
        # 增强的边缘特征用于分类
        enhanced_edges = [self.edge_enhance[i](edge_maps[i]) for i in range(self.nl)]
        
        # 特征融合 - 将边缘特征与原始特征融合
        fused_features = []
        for i in range(self.nl):
            # 融合边缘特征
            fused_x = self.edge_fusion[i](torch.cat([x[i], edge_maps[i]], 1))
            fused_features.append(fused_x)
        
        # 使用融合后的特征进行检测
        for i in range(self.nl):
            # 回归预测
            bbox_pred = self.cv2[i](fused_features[i])
            
            # 分类预测 - 边缘特征增强
            cls_pred = self.cv3[i](fused_features[i])
            cls_pred = cls_pred + enhanced_edges[i] * 0.1  # 边缘特征加权增强分类
            
            # 组合预测结果
            x[i] = torch.cat([bbox_pred, cls_pred], 1)
        
        if self.training:
            return x, edge_maps  # 训练时返回边缘特征供监督
        
        # 推理路径
        y = self._inference(x)
        
        # 在导出模式下只返回检测结果，否则也返回边缘特征
        return y if self.export else (y, x, edge_maps)
    
    def _inference(self, x):
        """解码预测并生成最终检测结果"""
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        return torch.cat((dbox, cls.sigmoid()), 1)
    
    def decode_bboxes(self, bboxes, anchors):
        """解码边界框预测"""
        return dist2bbox(bboxes, anchors, xywh=True, dim=1)
    
    def bias_init(self):
        """初始化偏置"""
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0  # 边界框
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)  # 类别预测
        # 也可以为边缘特征分支添加特定的初始化
        for edge_module in self.edge_enhance:
            edge_module[-1].bias.data.zero_()




您需要在ultralytics/nn/tasks.py中修改DetectionModel类，更改检测头为我们新设计的EdgeAwareDetect：
from ultralytics.nn.modules import EdgeAwareDetect

class DetectionModel(BaseModel):
    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
        super().__init__()
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)

        # 修改YAML配置，使用EdgeAwareDetect替代标准Detect
        for i, (f, n, m, args) in enumerate(self.yaml["head"]):
            if m == "Detect":
                self.yaml["head"][i][2] = "EdgeAwareDetect"

        # 其余代码保持不变
        # ...