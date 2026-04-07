import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Union

# 从全局状态获取边缘特征
# 确保路径正确
from ultralytics.nn.modules.network.global_state import global_state
from ultralytics.utils.ops import make_divisible
# 导入原始 Detect 可能用到的辅助模块/函数
from .conv import Conv # 假设 Conv 在同级目录的 conv.py
from .block import DFL # 假设 DFL 在同级目录的 block.py
from ultralytics.utils.tal import make_anchors, dist2bbox # 从 utils 导入

class EdgeAwareDetect(nn.Module):
    """
    基于 YOLOv8 Detect 头的边缘感知检测头。
    在标准 Detect 头结构基础上，融合了全局边缘特征。
    """
    dynamic = False  # 强制进行网格重构以兼容动态输入
    export = False  # export mode
    shape = None
    anchors = torch.empty(0)  # 初始化 anchors
    strides = torch.empty(0)  # 初始化 strides

    def __init__(self, nc=80, edge_ch=64, ch: Tuple[int, ...]=()):
        """
        初始化 EdgeAwareDetect 模块.
        Args:
            nc (int): 类别数量. Defaults to 80.
            edge_ch (int): 边缘特征图的通道数. Defaults to 64.
            ch (tuple): 来自 Neck 的输入特征图通道列表. Defaults to ().
        """
        super().__init__()
        self.nc = nc  # 类别数量
        self.nl = len(ch)  # 检测层数量
        self.edge_ch = edge_ch # 边缘特征通道数
        self.reg_max = 16  # DFL 通道数 (通常固定为16)
        self.no = nc + self.reg_max * 4  # 每个 anchor 的输出数量 (类别 + 4*回归分布)
        self.stride = torch.zeros(self.nl)  # strides 在构建时计算

        # --- 构建预测卷积层 ---
        # 这些卷积层现在需要处理 Neck 特征 + 边缘特征
        self.cv2 = nn.ModuleList() # Bbox 预测卷积层
        self.cv3 = nn.ModuleList() # Class 预测卷积层

        for i in range(self.nl):
            # 输入通道 = Neck特征通道 ch[i] + 边缘特征通道 edge_ch
            combined_ch = ch[i] + self.edge_ch
            # 计算回归分支的中间通道
            c2_hidden = max((16, ch[i] // 4, self.reg_max * 4))
            # 计算分类分支的中间通道
            c3_hidden = max(ch[i], min(self.nc, 100)) # 保持与Detect一致，限制最大通道数

            # 回归预测分支 (cv2): Conv(combined -> hidden) -> Conv(hidden -> hidden) -> Conv(hidden -> 4*reg_max)
            self.cv2.append(nn.Sequential(
                Conv(combined_ch, c2_hidden, 3),
                Conv(c2_hidden, c2_hidden, 3),
                nn.Conv2d(c2_hidden, 4 * self.reg_max, 1) # 输出回归分布
            ))
            # 分类预测分支 (cv3): Conv(combined -> hidden) -> Conv(hidden -> hidden) -> Conv(hidden -> nc)
            self.cv3.append(nn.Sequential(
                Conv(combined_ch, c3_hidden, 3),
                Conv(c3_hidden, c3_hidden, 3),
                nn.Conv2d(c3_hidden, self.nc, 1) # 输出类别分数
            ))

        # DFL 模块 (如果 reg_max > 1)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        # 错误/状态跟踪 (可选)
        self._error_count_edge_missing = 0
        self._max_errors_edge_missing = 5 # 最多打印5次警告

    def forward(self, x: List[torch.Tensor]) -> Union[List[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]]:
        """
        前向传播函数.
        Args:
            x (list[Tensor]): 来自 Neck 的特征图列表 (e.g., [P3, P4, P5]).
                                形状如 [B, ch[0], H0, W0], [B, ch[1], H1, W1], ...
        Returns:
            训练模式: 返回一个包含每个层原始输出的列表 [Tensor(B, no, H0, W0), ...].
            推理模式: 返回 (decoded_boxes, cls_scores, raw_outputs).
                      其中 decoded_boxes: [B, A, 4], cls_scores: [B, nc, A]
        """
        shape = x[0].shape  # 获取第一个输入特征图的形状 (B, C, H, W) for B
        outputs = []
        edge_features_processed_flag = False # 标记是否已处理边缘特征引用

        # 1. 从全局状态获取边缘特征 (只需要获取一次)
        edge_features = global_state.get_edge_features()

        if edge_features is None:
            # 如果边缘特征不存在 (例如，在模型刚开始或某些特定流程下)
            if self._error_count_edge_missing < self._max_errors_edge_missing:
                 print(f"警告 (EdgeAwareDetect): 未找到全局边缘特征。将使用零张量进行填充。")
                 self._error_count_edge_missing += 1
            # 创建一个与第一个输入层匹配的零张量作为替代
            # 使用 x[0] 的 H, W 作为初始大小，后续会调整
            dummy_edge = torch.zeros(shape[0], self.edge_ch, shape[2], shape[3],
                                     device=x[0].device, dtype=x[0].dtype)
        else:
            dummy_edge = None # 表示我们拥有真实的边缘特征

        # 2. 遍历来自 Neck 的每个尺度的特征图
        for i in range(self.nl):
            xi = x[i] # 当前尺度的 Neck 特征图 [B, ch[i], Hi, Wi]
            xi_shape = xi.shape # [B, C, Hi, Wi]

            # 3. 准备当前尺度的边缘特征
            current_edge = None
            if edge_features is not None: # 使用真实的边缘特征
                current_edge = edge_features
            elif dummy_edge is not None: # 使用零填充的替代特征
                # 需要调整 dummy_edge 的大小以匹配当前层 xi
                if dummy_edge.shape[2:] != xi_shape[2:]:
                    try:
                        dummy_edge = F.interpolate(
                            dummy_edge,
                            size=xi_shape[2:],
                            mode='bilinear',
                            align_corners=False
                        )
                    except Exception as e:
                        print(f"警告 (EdgeAwareDetect): 调整零填充边缘特征大小出错: {e}。层 {i} 可能受影响。")
                        # 创建一个新的特定大小的零张量作为后备
                        dummy_edge = torch.zeros(xi_shape[0], self.edge_ch, xi_shape[2], xi_shape[3],
                                                 device=xi.device, dtype=xi.dtype)
                current_edge = dummy_edge
            else: # 理论上不应发生，但作为保险
                 print(f"错误 (EdgeAwareDetect): 边缘特征既不存在也无法创建零填充！")
                 current_edge = torch.zeros(xi_shape[0], self.edge_ch, xi_shape[2], xi_shape[3],
                                             device=xi.device, dtype=xi.dtype)

            #   a. 确保设备和类型一致 (主要针对真实边缘特征)
            if edge_features is not None: # 只在有真实特征时检查和转换
                if current_edge.device != xi.device:
                    current_edge = current_edge.to(device=xi.device)
                if current_edge.dtype != xi.dtype:
                    current_edge = current_edge.to(dtype=xi.dtype)

                #   b. 调整真实边缘特征大小以匹配 xi
                if current_edge.shape[2:] != xi_shape[2:]:
                    try:
                        current_edge = F.interpolate(
                            current_edge,
                            size=xi_shape[2:],
                            mode='bilinear', # 或者 'nearest'
                            align_corners=False # 通常设为 False
                        )
                    except Exception as e:
                         # 如果插值失败，打印错误并使用零填充
                         print(f"警告 (EdgeAwareDetect): 调整真实边缘特征大小出错: {e}。层 {i} 使用零填充。")
                         current_edge = torch.zeros(xi_shape[0], self.edge_ch, xi_shape[2], xi_shape[3],
                                                     device=xi.device, dtype=xi.dtype)

            # 4. 融合特征: Neck 特征 + 调整后的边缘特征
            try:
                # [B, ch[i], Hi, Wi] + [B, edge_ch, Hi, Wi] -> [B, ch[i] + edge_ch, Hi, Wi]
                combined_xi = torch.cat([xi, current_edge], dim=1)
            except RuntimeError as e:
                print(f"错误 (EdgeAwareDetect): 特征融合失败于层 {i}。"
                      f" xi shape: {xi.shape}, current_edge shape: {current_edge.shape}. Error: {e}")
                # 出错处理：创建一个通道数匹配的张量（用0填充边缘部分）
                combined_xi = torch.cat([xi, torch.zeros_like(current_edge)], dim=1)

            # 5. 通过该层的预测卷积层 (输入是融合后的特征)
            #   a. 边界框预测分支
            pred_box = self.cv2[i](combined_xi) # [B, 4*reg_max, Hi, Wi]
            #   b. 类别预测分支
            pred_cls = self.cv3[i](combined_xi) # [B, nc, Hi, Wi]

            #   c. 将预测结果拼接起来 [B, no, Hi, Wi]
            outputs.append(torch.cat((pred_box, pred_cls), 1))

        # 6. 处理全局状态引用计数 (在循环外执行一次)
        #    只有在成功获取并使用了真实 edge_features 时才释放
        if edge_features is not None and not edge_features_processed_flag:
            global_state.release_reference()
            edge_features_processed_flag = True # 标记已释放

        # 7. 根据模式格式化输出
        if self.training:
            # 训练时返回原始输出列表，损失函数会处理
            return outputs
        else:
            # 推理模式 (与 Detect 类似)
            # a. 计算 anchors 和 strides (如果需要)
            #    使用原始的 4D outputs 列表
            if self.dynamic or self.shape != shape:
                 self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(outputs, self.stride, 0.5))
                 self.shape = shape

            # b. 将所有层的输出 reshape 并拼接
            #   outputs: List[[B, no, Hi, Wi]] -> outputs_reshaped: List[[B, no, Hi*Wi]]
            outputs_reshaped = [o.view(shape[0], self.no, -1) for o in outputs]
            #   pred_cat: [B, no, Sum(Hi*Wi)]
            pred_cat = torch.cat(outputs_reshaped, 2)

            # c. 分离 box 和 class 预测
            #    box: [B, 4*reg_max, A], cls: [B, nc, A] (A = Sum(Hi*Wi))
            box, cls = pred_cat.split((self.reg_max * 4, self.nc), 1)

            # d. 应用 DFL 并解码边界框
            #    dbox: [B, 4, A] (解码后的 xywh 格式)
            #    self.anchors 需要是 [2, A] 或 [1, 2, A]
            #    make_anchors 返回的是 [A, 2]，转置后是 [2, A]
            dbox = dist2bbox(self.dfl(box), self.anchors.unsqueeze(0), xywh=True, dim=1)
            #    将解码后的相对偏移量乘以步长得到实际像素坐标/比例
            dbox *= self.strides # self.strides 应该是 [1, 1, A] 或 [nl] -> broadcast

            # e. 返回解码后的box [B, A, 4], 原始类别logits [B, nc, A], 和原始层输出列表
            #    注意：返回的 dbox 形状是 [B, 4, A]，需要调整一下以匹配常见的 NMS 输入格式
            #    NMS 通常期望 [B, NumAncors, 4+1+nc] 或 [NumAncors, 4+1+nc] per image
            #    我们返回解码后的 dbox [B, 4, A] 和 cls logits [B, nc, A]
            #    后续的 NMS 处理函数 (如 ultralytics/utils/ops.py::non_max_suppression)
            #    需要能够处理这种格式。
            #    为了与之前的修改兼容（避免修改 validator），我们返回特定元组
            return dbox, cls, outputs # (decoded_boxes [B,4,A], cls_logits [B,nc,A], raw_outputs List[[B,no,H,W]])

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        # 这个函数依赖于 self.stride 被正确设置
        # self.stride 通常在模型构建时（例如在 tasks.py 的 parse_model）计算得出
        if hasattr(self, 'stride') and self.stride.max() > 0: # 只有当 stride 可用时才初始化
            for i in range(self.nl):
                # 获取对应层的最后卷积层 (nn.Conv2d)
                # 回归分支的最后一个卷积层
                b_conv_box = self.cv2[i][-1]
                # 分类分支的最后一个卷积层
                b_conv_cls = self.cv3[i][-1]

                # 初始化类别偏置 (基于先验概率，与 Detect 相同)
                prior_prob = 0.01
                bias_value = -math.log((1 - prior_prob) / prior_prob)
                if hasattr(b_conv_cls, 'bias') and b_conv_cls.bias is not None:
                    nn.init.constant_(b_conv_cls.bias, bias_value)

                # 初始化回归偏置 (可以像Detect一样初始化为1，或保持默认/0)
                # Detect 初始化为 1.0
                if hasattr(b_conv_box, 'bias') and b_conv_box.bias is not None:
                     nn.init.constant_(b_conv_box.bias, 1.0)
        else:
            print("警告 (EdgeAwareDetect): Stride 未正确设置或未计算，跳过偏置初始化。")

    # 如果需要明确定义 decode_bboxes，可以像 Detect 那样
    # def decode_bboxes(self, bboxes, anchors):
    #     """解码边界框."""
    #     return dist2bbox(bboxes, anchors, xywh=True, dim=1) # xywh=True for standard bbox

# 注意：这个实现假设后续的处理（如损失计算、NMS）能够正确处理 `forward` 方法返回的格式。
# 特别是推理时返回的 (dbox, cls, outputs) 元组。
# 之前对 `tasks.py` 和 `val.py` 的修改是为了适应这种返回格式。

class OptimizedGSCNN_edge(nn.Module):
    """
    OptimizedGSCNN_edge.

    A class that implements an optimized version of the GSCNN model with edge awareness.

    Attributes:
        backbone (nn.Module): The backbone network.
        edge_detector (nn.Module): The edge detector network.
        decoder (nn.Module): The decoder network.
        head (nn.Module): The head network.
        stride (int): The stride of the model.
        names (dict): The names of the classes.
    """

    def __init__(self, backbone, edge_detector, decoder, head, stride=32, names=None):
        """
        Initialize the OptimizedGSCNN_edge.

        Args:
            backbone (nn.Module): The backbone network.
            edge_detector (nn.Module): The edge detector network.
            decoder (nn.Module): The decoder network.
            head (nn.Module): The head network.
            stride (int, optional): The stride of the model. Defaults to 32.
            names (dict, optional): The names of the classes. Defaults to None.
        """
        super().__init__()
        self.backbone = backbone
        self.edge_detector = edge_detector
        self.decoder = decoder
        self.head = head
        self.stride = stride
        self.names = names

    def forward(self, x):
        """
        Forward pass of the OptimizedGSCNN_edge.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor.
        """
        # 1. 获取全局状态
        global_state = GlobalStateManager()
        current_batch_norm_bboxes = global_state.get_feature('current_batch_norm_bboxes')
        print(f"调试 (OptimizedGSCNN_edge.forward): 获取到 current_batch_norm_bboxes: {current_batch_norm_bboxes is not None}")

        # 2. 检查边界框信息
        if current_batch_norm_bboxes is None:
            print("警告 (OptimizedGSCNN_edge.forward): 未找到边界框信息，将使用默认处理")
            return self._default_forward(x)

        # 3. 处理边界框
        try:
            # 3.1 提取特征
            features = self.backbone(x)
            print(f"调试 (OptimizedGSCNN_edge.forward): 提取特征完成，特征形状: {[f.shape for f in features]}")

            # 3.2 检测边缘
            edge_features = self.edge_detector(features)
            print(f"调试 (OptimizedGSCNN_edge.forward): 边缘检测完成，边缘特征形状: {edge_features.shape}")

            # 3.3 解码特征
            decoded_features = self.decoder(features, edge_features)
            print(f"调试 (OptimizedGSCNN_edge.forward): 特征解码完成，解码特征形状: {decoded_features.shape}")

            # 3.4 生成输出
            output = self.head(decoded_features)
            print(f"调试 (OptimizedGSCNN_edge.forward): 生成输出完成，输出形状: {output.shape}")

            return output

        except Exception as e:
            print(f"错误 (OptimizedGSCNN_edge.forward): 处理边界框时发生错误: {str(e)}")
            return self._default_forward(x)

    def _default_forward(self, x):
        """
        Default forward pass when no boundary box information is available.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor.
        """
        print("警告 (OptimizedGSCNN_edge._default_forward): 使用默认前向传播")
        features = self.backbone(x)
        edge_features = self.edge_detector(features)
        decoded_features = self.decoder(features, edge_features)
        return self.head(decoded_features)
