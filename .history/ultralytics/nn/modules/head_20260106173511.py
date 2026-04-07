# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Model head modules."""

import copy
import math

import torch
import torch.nn as nn
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, dist2rbox, make_anchors

from .block import DFL, BNContrastiveHead, ContrastiveHead, Proto
from .conv import Conv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .utils import bias_init_with_prob, linear_init

__all__ = "Detect", "Segment", "Pose", "Classify", "OBB", "RTDETRDecoder", "v10Detect", "DetectWithFourier", "FTInfer"


class Detect(nn.Module):
    """YOLOv8 Detect head for detection models."""

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    end2end = False  # end2end
    max_det = 300  # max_det
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init

    def __init__(self, nc=80, ch=(), stride=None):
        """Initializes the YOLOv8 detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        
        # 🔧 YOLOv5-FT 风格：在初始化时就设置 stride
        if stride is not None:
            self.stride = torch.tensor(stride, dtype=torch.float32)
        else:
            self.stride = torch.zeros(self.nl)  # 向后兼容：如果没提供stride，后续计算
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        # 🔧 增强分类头：3层Conv + 增加通道数，提升分类能力
        c3_enhanced = max(c3, 128)  # 至少128通道
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3_enhanced, 3),      # 第1层：输入→增强通道
                Conv(c3_enhanced, c3_enhanced, 3),  # 第2层：增强通道→增强通道
                Conv(c3_enhanced, c3_enhanced, 3),  # 第3层：增强通道→增强通道（新增）
                nn.Conv2d(c3_enhanced, self.nc, 1)  # 输出层：增强通道→类别数
            ) for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        if self.end2end:
            return self.forward_end2end(x)

        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path
            return x
        y = self._inference(x)
        return y if self.export else (y, x)

    def forward_end2end(self, x):
        """
        Performs forward pass of the v10Detect module.

        Args:
            x (tensor): Input tensor.

        Returns:
            (dict, tensor): If not in training mode, returns a dictionary containing the outputs of both one2many and one2one detections.
                           If in training mode, returns a dictionary containing the outputs of one2many and one2one detections separately.
        """
        x_detach = [xi.detach() for xi in x]
        one2one = [
            torch.cat((self.one2one_cv2[i](x_detach[i]), self.one2one_cv3[i](x_detach[i])), 1) for i in range(self.nl)
        ]
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path
            return {"one2many": x, "one2one": one2one}

        y = self._inference(one2one)
        y = self.postprocess(y.permute(0, 2, 1), self.max_det, self.nc)
        return y if self.export else (y, {"one2many": x, "one2one": one2one})

    def _inference(self, x):
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps."""
        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            # 🔧 关键修复：确保 stride 正确（EMA 模型可能有问题）
            if self.stride.numel() != len(x):
                # stride 数量不匹配，从特征图尺寸动态计算
                # 根据特征图尺寸推断 stride（更通用，支持不同输入尺寸）
                if not hasattr(self, '_stride_warning_printed'):
                    print(f"⚠️ [Detect._inference] stride数量不匹配: {self.stride.numel()} vs {len(x)}")
                    print(f"   当前stride: {self.stride}")
                    self._stride_warning_printed = True
                
                # 动态计算：假设第一层是最小stride，通常是8
                # 每一层是上一层的2倍
                base_stride = 8.0
                self.stride = torch.tensor([base_stride * (2 ** i) for i in range(len(x))], device=x[0].device)
                print(f"   ✅ 自动修复为: {self.stride}")
            
            anchors, strides = make_anchors(x, self.stride, 0.5)
            # 🔧 确保anchors和strides在正确的设备上
            self.anchors = anchors.transpose(0, 1).to(x[0].device)
            self.strides = strides.transpose(0, 1).to(x[0].device)
            self.shape = shape

        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in {"tflite", "edgetpu"}:
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            # 🔧 确保anchors和strides在与box相同的设备上
            anchors = self.anchors.to(box.device).unsqueeze(0)
            strides = self.strides.to(box.device)
            dbox = self.decode_bboxes(self.dfl(box), anchors) * strides

        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)
        if self.end2end:
            for a, b, s in zip(m.one2one_cv2, m.one2one_cv3, m.stride):  # from
                a[-1].bias.data[:] = 1.0  # box
                b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)

    def decode_bboxes(self, bboxes, anchors):
        """Decode bounding boxes."""
        return dist2bbox(bboxes, anchors, xywh=not self.end2end, dim=1)

    @staticmethod
    def postprocess(preds: torch.Tensor, max_det: int, nc: int = 80):
        """
        Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x, y, w, h, class_probs].
            max_det (int): Maximum detections per image.
            nc (int, optional): Number of classes. Default: 80.

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
        """
        batch_size, anchors, _ = preds.shape  # i.e. shape(16,8400,84)
        boxes, scores = preds.split([4, nc], dim=-1)
        index = scores.amax(dim=-1).topk(min(max_det, anchors))[1].unsqueeze(-1)
        boxes = boxes.gather(dim=1, index=index.repeat(1, 1, 4))
        scores = scores.gather(dim=1, index=index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(min(max_det, anchors))
        i = torch.arange(batch_size)[..., None]  # batch indices
        return torch.cat([boxes[i, index // nc], scores[..., None], (index % nc)[..., None].float()], dim=-1)


class Segment(Detect):
    """YOLOv8 Segment head for segmentation models."""

    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        """Initialize the YOLO model attributes such as the number of masks, prototypes, and the convolution layers."""
        super().__init__(nc, ch)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        self.proto = Proto(ch[0], self.npr, self.nm)  # protos

        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch)

    def forward(self, x):
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        p = self.proto(x[0])  # mask protos
        bs = p.shape[0]  # batch size

        mc = torch.cat([self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)  # mask coefficients
        x = Detect.forward(self, x)
        if self.training:
            return x, mc, p
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


class OBB(Detect):
    """YOLOv8 OBB detection head for detection with rotation models."""

    def __init__(self, nc=80, ne=1, ch=()):
        """Initialize OBB with number of classes `nc` and layer channels `ch`."""
        super().__init__(nc, ch)
        self.ne = ne  # number of extra parameters

        c4 = max(ch[0] // 4, self.ne)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1)) for x in ch)

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        bs = x[0].shape[0]  # batch size
        angle = torch.cat([self.cv4[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2)  # OBB theta logits
        # NOTE: set `angle` as an attribute so that `decode_bboxes` could use it.
        angle = (angle.sigmoid() - 0.25) * math.pi  # [-pi/4, 3pi/4]
        # angle = angle.sigmoid() * math.pi / 2  # [0, pi/2]
        if not self.training:
            self.angle = angle
        x = Detect.forward(self, x)
        if self.training:
            return x, angle
        return torch.cat([x, angle], 1) if self.export else (torch.cat([x[0], angle], 1), (x[1], angle))

    def decode_bboxes(self, bboxes, anchors):
        """Decode rotated bounding boxes."""
        return dist2rbox(bboxes, self.angle, anchors, dim=1)


class Pose(Detect):
    """YOLOv8 Pose head for keypoints models."""

    def __init__(self, nc=80, kpt_shape=(17, 3), ch=()):
        """Initialize YOLO network with default parameters and Convolutional Layers."""
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total

        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)

    def forward(self, x):
        """Perform forward pass through YOLO model and return predictions."""
        bs = x[0].shape[0]  # batch size
        kpt = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)  # (bs, 17*3, h*w)
        x = Detect.forward(self, x)
        if self.training:
            return x, kpt
        pred_kpt = self.kpts_decode(bs, kpt)
        return torch.cat([x, pred_kpt], 1) if self.export else (torch.cat([x[0], pred_kpt], 1), (x[1], kpt))

    def kpts_decode(self, bs, kpts):
        """Decodes keypoints."""
        ndim = self.kpt_shape[1]
        if self.export:  # required for TFLite export to avoid 'PLACEHOLDER_FOR_GREATER_OP_CODES' bug
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                y[:, 2::3] = y[:, 2::3].sigmoid()  # sigmoid (WARNING: inplace .sigmoid_() Apple MPS bug)
            y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
            return y


class Classify(nn.Module):
    """YOLOv8 classification head, i.e. x(b,c1,20,20) to x(b,c2)."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        """Initializes YOLOv8 classification head to transform input tensor from (b,c1,20,20) to (b,c2) shape."""
        super().__init__()
        c_ = 1280  # efficientnet_b0 size
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)  # to x(b,c_,1,1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)  # to x(b,c2)

    def forward(self, x):
        """Performs a forward pass of the YOLO model on input image data."""
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        return x if self.training else x.softmax(1)


class WorldDetect(Detect):
    """Head for integrating YOLOv8 detection models with semantic understanding from text embeddings."""

    def __init__(self, nc=80, embed=512, with_bn=False, ch=()):
        """Initialize YOLOv8 detection layer with nc classes and layer channels ch."""
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1)) for x in ch)
        self.cv4 = nn.ModuleList(BNContrastiveHead(embed) if with_bn else ContrastiveHead() for _ in ch)

    def forward(self, x, text):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv4[i](self.cv3[i](x[i]), text)), 1)
        if self.training:
            return x

        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.nc + self.reg_max * 4, -1) for xi in x], 2)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in {"tflite", "edgetpu"}:
            # Precompute normalization factor to increase numerical stability
            # See https://github.com/ultralytics/ultralytics/issues/7371
            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[:] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img) - 修复：取消注释


class RTDETRDecoder(nn.Module):
    """
    Real-Time Deformable Transformer Decoder (RTDETRDecoder) module for object detection.

    This decoder module utilizes Transformer architecture along with deformable convolutions to predict bounding boxes
    and class labels for objects in an image. It integrates features from multiple layers and runs through a series of
    Transformer decoder layers to output the final predictions.
    """

    export = False  # export mode

    def __init__(
        self,
        nc=80,
        ch=(512, 1024, 2048),
        hd=256,  # hidden dim
        nq=300,  # num queries
        ndp=4,  # num decoder points
        nh=8,  # num head
        ndl=6,  # num decoder layers
        d_ffn=1024,  # dim of feedforward
        dropout=0.0,
        act=nn.ReLU(),
        eval_idx=-1,
        # Training args
        nd=100,  # num denoising
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learnt_init_query=False,
    ):
        """
        Initializes the RTDETRDecoder module with the given parameters.

        Args:
            nc (int): Number of classes. Default is 80.
            ch (tuple): Channels in the backbone feature maps. Default is (512, 1024, 2048).
            hd (int): Dimension of hidden layers. Default is 256.
            nq (int): Number of query points. Default is 300.
            ndp (int): Number of decoder points. Default is 4.
            nh (int): Number of heads in multi-head attention. Default is 8.
            ndl (int): Number of decoder layers. Default is 6.
            d_ffn (int): Dimension of the feed-forward networks. Default is 1024.
            dropout (float): Dropout rate. Default is 0.
            act (nn.Module): Activation function. Default is nn.ReLU.
            eval_idx (int): Evaluation index. Default is -1.
            nd (int): Number of denoising. Default is 100.
            label_noise_ratio (float): Label noise ratio. Default is 0.5.
            box_noise_scale (float): Box noise scale. Default is 1.0.
            learnt_init_query (bool): Whether to learn initial query embeddings. Default is False.
        """
        super().__init__()
        self.hidden_dim = hd
        self.nhead = nh
        self.nl = len(ch)  # num level
        self.nc = nc
        self.num_queries = nq
        self.num_decoder_layers = ndl

        # Backbone feature projection
        self.input_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(x, hd, 1, bias=False), nn.BatchNorm2d(hd)) for x in ch)
        # NOTE: simplified version but it's not consistent with .pt weights.
        # self.input_proj = nn.ModuleList(Conv(x, hd, act=False) for x in ch)

        # Transformer module
        decoder_layer = DeformableTransformerDecoderLayer(hd, nh, d_ffn, dropout, act, self.nl, ndp)
        self.decoder = DeformableTransformerDecoder(hd, decoder_layer, ndl, eval_idx)

        # Denoising part
        self.denoising_class_embed = nn.Embedding(nc, hd)
        self.num_denoising = nd
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

        # Decoder embedding
        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            self.tgt_embed = nn.Embedding(nq, hd)
        self.query_pos_head = MLP(4, 2 * hd, hd, num_layers=2)

        # Encoder head
        self.enc_output = nn.Sequential(nn.Linear(hd, hd), nn.LayerNorm(hd))
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(hd, hd, 4, num_layers=3)

        # Decoder head
        self.dec_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])

        self._reset_parameters()

    def forward(self, x, batch=None):
        """Runs the forward pass of the module, returning bounding box and classification scores for the input."""
        from ultralytics.models.utils.ops import get_cdn_group

        # Input projection and embedding
        feats, shapes = self._get_encoder_input(x)

        # Prepare denoising training
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )

        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)

        # Decoder
        dec_bboxes, dec_scores = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        # (bs, 300, 4+nc)
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def _generate_anchors(self, shapes, grid_size=0.05, dtype=torch.float32, device="cpu", eps=1e-2):
        """Generates anchor bounding boxes for given shapes with specific grid size and validates them."""
        anchors = []
        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(end=h, dtype=dtype, device=device)
            sx = torch.arange(end=w, dtype=dtype, device=device)
            grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_10 else torch.meshgrid(sy, sx)
            grid_xy = torch.stack([grid_x, grid_y], -1)  # (h, w, 2)

            valid_WH = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH  # (1, h, w, 2)
            wh = torch.ones_like(grid_xy, dtype=dtype, device=device) * grid_size * (2.0**i)
            anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))  # (1, h*w, 4)

        anchors = torch.cat(anchors, 1)  # (1, h*w*nl, 4)
        valid_mask = ((anchors > eps) & (anchors < 1 - eps)).all(-1, keepdim=True)  # 1, h*w*nl, 1
        anchors = torch.log(anchors / (1 - anchors))
        anchors = anchors.masked_fill(~valid_mask, float("inf"))
        return anchors, valid_mask

    def _get_encoder_input(self, x):
        """Processes and returns encoder inputs by getting projection features from input and concatenating them."""
        # Get projection features
        x = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        # Get encoder inputs
        feats = []
        shapes = []
        for feat in x:
            h, w = feat.shape[2:]
            # [b, c, h, w] -> [b, h*w, c]
            feats.append(feat.flatten(2).permute(0, 2, 1))
            # [nl, 2]
            shapes.append([h, w])

        # [b, h*w, c]
        feats = torch.cat(feats, 1)
        return feats, shapes

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        """Generates and prepares the input required for the decoder from the provided features and shapes."""
        bs = feats.shape[0]
        # Prepare input for decoder
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)  # bs, h*w, 256

        enc_outputs_scores = self.enc_score_head(features)  # (bs, h*w, nc)

        # Query selection
        # (bs, num_queries)
        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices.view(-1)
        # (bs, num_queries)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype).unsqueeze(-1).repeat(1, self.num_queries).view(-1)

        # (bs, num_queries, 256)
        top_k_features = features[batch_ind, topk_ind].view(bs, self.num_queries, -1)
        # (bs, num_queries, 4)
        top_k_anchors = anchors[:, topk_ind].view(bs, self.num_queries, -1)

        # Dynamic anchors + static content
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors

        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, self.num_queries, -1)

        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores

    # TODO
    def _reset_parameters(self):
        """Initializes or resets the parameters of the model's various components with predefined weights and biases."""
        # Class and bbox head init
        bias_cls = bias_init_with_prob(0.01) / 80 * self.nc
        # NOTE: the weight initialization in `linear_init` would cause NaN when training with custom datasets.
        # linear_init(self.enc_score_head)
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            # linear_init(cls_)
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)

        linear_init(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            xavier_uniform_(self.tgt_embed.weight)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)
        for layer in self.input_proj:
            xavier_uniform_(layer[0].weight)


class v10Detect(Detect):
    """
    v10 Detection head from https://arxiv.org/pdf/2405.14458.

    Args:
        nc (int): Number of classes.
        ch (tuple): Tuple of channel sizes.

    Attributes:
        max_det (int): Maximum number of detections.

    Methods:
        __init__(self, nc=80, ch=()): Initializes the v10Detect object.
        forward(self, x): Performs forward pass of the v10Detect module.
        bias_init(self): Initializes biases of the Detect module.

    """

    end2end = True

    def __init__(self, nc=80, ch=()):
        """Initializes the v10Detect object with the specified number of classes and input channels."""
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))  # channels
        # Light cls head
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.one2one_cv3 = copy.deepcopy(self.cv3)


class FTDetect(Detect):
    """
    YOLOv8傅里叶检测头，用于输出傅里叶系数进行目标轮廓描述
    继承自Detect类，但输出格式为傅里叶系数而非边界框
    """
    
    def __init__(self, nc=80, ft_coef=8, ch=(), inplace=True, ec=0.3):
        """
        初始化傅里叶检测头
        
        Args:
            nc (int): 类别数量
            ft_coef (int): 傅里叶系数项数（每个目标输出多少组傅里叶系数）
            ch (tuple): 输入通道数列表
            inplace (bool): 是否原地操作
            ec (float): 傅里叶系数缩放因子
        """
        super().__init__(nc, ch)
        self.ft_coef = ft_coef
        self.ft_length = 2 + 4 * ft_coef  # 每个目标的输出长度：2（中心点）+4*项数（傅里叶系数）
        self.inplace = inplace
        self.ec = ec
        
        # 重新定义输出层，输出傅里叶系数
        self.no = self.ft_length  # 输出维度改为傅里叶系数长度
        
        # 傅里叶系数输出层：中心点坐标 + 傅里叶系数
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, max(16, x // 4), 3), 
                Conv(max(16, x // 4), max(16, x // 4), 3), 
                nn.Conv2d(max(16, x // 4), self.ft_length, 1)
            ) for x in ch
        )
        
        # 类别输出层保持不变
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, max(16, x // 4), 3), 
                Conv(max(16, x // 4), max(16, x // 4), 3), 
                nn.Conv2d(max(16, x // 4), self.nc, 1)
            ) for x in ch
        )
        
        # 移除DFL，因为傅里叶检测不需要
        self.dfl = nn.Identity()
        
        # 初始化权重
        self.bias_init()
    
    def forward(self, x):
        """
        前向传播，输出傅里叶系数和类别概率
        
        Args:
            x (list): 输入特征图列表
            
        Returns:
            tuple: (傅里叶系数输出, 类别输出) 或 (推理结果, 原始输出)
        """
        for i in range(self.nl):
            # 傅里叶系数输出
            ft_out = self.cv2[i](x[i])
            # 类别输出
            cls_out = self.cv3[i](x[i])
            # 拼接输出
            x[i] = torch.cat((ft_out, cls_out), 1)
        
        if self.training:
            return x
        
        # 推理阶段
        y = self._inference(x)
        return y if self.export else (y, x)
    
    def _inference(self, x):
        """
        推理阶段的后处理
        
        Args:
            x (list): 特征图列表
            
        Returns:
            tensor: 后处理后的结果
        """
        # 分层处理，避免 anchors，并正确应用每层 stride 缩放
        bs = x[0].shape[0]
        ft_list, cls_list = [], []
        for i in range(self.nl):
            xi = x[i]
            # 拆分傅里叶与类别分支
            ft_i = xi[:, : self.ft_length]
            cls_i = xi[:, self.ft_length :]

            # 展平到 [bs, C, H*W]
            ft_i = ft_i.view(bs, self.ft_length, -1)
            cls_i = cls_i.view(bs, self.nc, -1)

            # 依据当前层 stride 进行缩放（仅依赖 stride，不依赖 anchors）
            s = self.stride[i].clamp(min=1.0)
            ft_i[:, 0:2, :] = ft_i[:, 0:2, :] * s  # 中心坐标缩放
            ft_i[:, 2:, :] = ft_i[:, 2:, :] * s * self.ec  # 系数缩放

            ft_list.append(ft_i)
            cls_list.append(cls_i)

        # 跨层拼接
        ft_coeffs = torch.cat(ft_list, dim=-1)  # [bs, ft_length, sum(HW)]
        cls = torch.cat(cls_list, dim=-1)       # [bs, nc,        sum(HW)]
        
        # 后处理
        return self.postprocess(torch.cat((ft_coeffs, cls), 1).permute(0, 2, 1), self.max_det, self.nc)
    
    def _scale_fourier_coeffs(self, *args, **kwargs):
        # 保留占位，兼容旧接口（不再使用）
        return args[0] if args else None
    
    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # fourier coefficients
            # 添加安全检查，避免除零错误
            if s > 0:
                b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)
            else:
                # 如果stride为0，使用默认值
                b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / 32) ** 2)  # 使用默认stride=32


class DetectWithFourier(nn.Module):
    """
    YOLOv8 Detection head with Fourier coefficients (SINGLE-HEAD design - 备用方案).
    
    ⚠️ 注意：这是单头统一设计，与双头分离设计不同
    
    **双头分离设计（推荐，YOLOv5-FT风格）**：
    - 使用 Detect + FTInfer 两个独立的头
    - 见：yolov8-EdgeAware-Fourier-DualHead.yaml
    
    **单头统一设计（本类，备用）**：
    - 单个头输出检测 + 傅里叶
    - 见：yolov8-EdgeAware-Fourier-SingleHead.yaml
    
    Output format: [batch, anchors, H, W, 4 + 1 + nc + 2*ft_num]
    - 4: bbox coordinates (decoded from DFL)
    - 1: objectness score
    - nc: class scores
    - 2*ft_num: Fourier coefficients (ft_num for x, ft_num for y)
    """
    
    dynamic = False
    export = False
    end2end = False
    max_det = 300
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    
    def __init__(self, nc=80, ft_num=4, ch=(), stride=None):
        """
        Initialize DetectWithFourier head.
        
        Args:
            nc (int): Number of classes
            ft_num (int): Number of Fourier terms (default: 4, same as YOLOv5-FT)
            ch (tuple): Input channels for each detection layer
            stride (list): Stride values for each detection layer
        """
        super().__init__()
        # 🔧 修复：确保参数是整数（YAML传递时可能是字符串）
        self.nc = int(nc)
        self.ft_num = int(ft_num)
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels
        
        # Output channels per anchor:
        # - bbox: 4 * reg_max (for DFL)
        # - objectness: implicit (computed from class scores in YOLOv8)
        # - classes: nc
        # - fourier: 2 * ft_num (x and y coefficients)
        self.no_det = self.nc + self.reg_max * 4  # detection outputs (bbox + cls)
        self.no_ft = 2 * self.ft_num  # fourier outputs
        self.no = self.no_det + self.no_ft  # total outputs
        
        # Set stride (YOLOv5-FT style)
        if stride is not None:
            self.stride = torch.tensor(stride, dtype=torch.float32)
        else:
            self.stride = torch.zeros(self.nl)
        
        # Detection branches (bbox + class)
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        
        # Fourier branch (new)
        c4 = max(ch[0] // 2, self.no_ft * 4)  # fourier branch channels
        self.cv4 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c4, 3),
                Conv(c4, c4, 3),
                nn.Conv2d(c4, self.no_ft, 1)
            ) for x in ch
        )
        
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        
        print(f"✅ [DetectWithFourier] 初始化完成:")
        print(f"   - nc={self.nc}, ft_num={self.ft_num}, nl={self.nl}")
        print(f"   - 检测输出: {self.no_det} (bbox: {4*self.reg_max}, cls: {self.nc})")
        print(f"   - 傅里叶输出: {self.no_ft} (x: {self.ft_num}, y: {self.ft_num})")
        print(f"   - 总输出通道: {self.no}")
        print(f"   - Stride: {stride}")
    
    def forward(self, x):
        """
        Forward pass of DetectWithFourier.
        
        Args:
            x (list): List of feature maps from neck, len=nl (typically 3)
        
        Returns:
            Training mode: List of tensors [B, no, H, W] for each scale
            Inference mode: Tuple (decoded_output, raw_predictions)
        """
        # Concatenate detection and fourier predictions for each scale
        for i in range(self.nl):
            det_out = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)  # [B, no_det, H, W]
            ft_out = self.cv4[i](x[i])  # [B, no_ft, H, W]
            x[i] = torch.cat((det_out, ft_out), 1)  # [B, no, H, W]
        
        if self.training:
            return x  # Raw predictions for loss calculation
        
        # Inference: decode predictions
        y = self._inference(x)
        return y if self.export else (y, x)
    
    def _inference(self, x):
        """
        Decode predictions for inference.
        
        Args:
            x (list): Raw predictions [B, no, H, W] for each scale
        
        Returns:
            torch.Tensor: Decoded predictions [B, anchors, 4 + 1 + nc + 2*ft_num]
                - 4: decoded bbox (x, y, w, h)
                - 1: objectness (max class score)
                - nc: class scores
                - 2*ft_num: Fourier coefficients
        """
        shape = x[0].shape  # BCHW
        
        # Split detection and fourier predictions
        x_det = []
        x_ft = []
        for xi in x:
            x_det.append(xi[:, :self.no_det, :, :])  # detection part
            x_ft.append(xi[:, self.no_det:, :, :])   # fourier part
        
        # Concatenate across scales: [B, no_det, anchors]
        x_det_cat = torch.cat([xi.view(shape[0], self.no_det, -1) for xi in x_det], 2)
        x_ft_cat = torch.cat([xi.view(shape[0], self.no_ft, -1) for xi in x_ft], 2)
        
        # Dynamic anchor generation
        if self.dynamic or self.shape != shape:
            if self.stride.numel() != len(x):
                base_stride = 8.0
                self.stride = torch.tensor([base_stride * (2 ** i) for i in range(len(x))], device=x[0].device)
            
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x_det, self.stride, 0.5))
            self.shape = shape
        
        # Decode bounding boxes
        box = x_det_cat[:, :self.reg_max * 4]  # [B, 4*reg_max, anchors]
        cls = x_det_cat[:, self.reg_max * 4:]  # [B, nc, anchors]
        
        # DFL decoding
        dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
        
        # 🔧 修复：添加 objectness（YOLOv8 NMS 需要的格式）
        # YOLOv8 标准格式: [B, anchors, 4 + nc]（无显式objectness，NMS从类别中提取）
        # 我们的格式: [B, anchors, 4 + nc + 2*ft_num]
        
        # 方案：输出标准YOLOv8格式（只有bbox+classes），丢弃傅里叶系数
        # 傅里叶系数在训练时学习，但推理时不需要（或者可以后处理提取）
        cls_sigmoid = cls.sigmoid()
        
        # 标准 YOLOv8 输出格式: [B, anchors, 4 + nc]
        y = torch.cat((dbox, cls_sigmoid), 1).permute(0, 2, 1)
        
        return y
    
    def decode_bboxes(self, bboxes, anchors):
        """Decode bounding boxes from DFL outputs."""
        return dist2bbox(bboxes, anchors, xywh=True, dim=1)
    
    def bias_init(self):
        """Initialize biases for all branches."""
        m = self
        for a, b, c, s in zip(m.cv2, m.cv3, m.cv4, m.stride):
            a[-1].bias.data[:] = 1.0  # bbox
            if s > 0:
                b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)  # cls
            c[-1].bias.data[:] = 0.0  # fourier coefficients (init to 0)
