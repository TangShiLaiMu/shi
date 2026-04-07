# Ultralytics YOLO 🚀, AGPL-3.0 license

import contextlib
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

import sys


from ultralytics.nn.modules import (
    AIFI,
    C1,
    C2,
    C3,
    C3TR,
    ELAN1,
    OBB,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    AConv,
    ADown,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C3Ghost,
    C3x,
    CBFuse,
    CBLinear,
    Classify,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    Detect,
    DetectWithFourier,
    FTDetect,
    EdgeAwareFTDetect,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Pose,
    RepC3,
    RepConv,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    RTDETRDecoder,
    SCDown,
    Segment,
    WorldDetect,
    v10Detect,
    FTDetect,
    VoVGSCSP, 
    VoVGSCSPC, 
    GSConv, 
    CoordAtt,
    SPDConv,
    space_to_depth,
    RegularStream,
    FeatureFusion,
    GatedConv,
    GatedSCNN,
    OptimizedGSCNN,
    OptimizedGSCNN_edge,
    FourierInfer,
    FourierFittingLayer,
    FourierPostProcessor,
    FourierDetect,
    EdgeAwareDetect,
    FTInfer,
)
from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
from ultralytics.nn.modules.edge_fourier_fusion import EdgeGuidedFusion
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, colorstr, emojis, yaml_load
from ultralytics.utils.checks import check_requirements, check_suffix, check_yaml
from ultralytics.utils.loss import (
    E2EDetectLoss,
    v8ClassificationLoss,
    v8DetectionLoss,
    v8OBBLoss,
    v8PoseLoss,
    v8SegmentationLoss,
)

from ultralytics.utils.ops import make_divisible
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    fuse_deconv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
    scale_img,
    time_sync,
)

from ultralytics.nn.modules.network.global_state import global_state # 确保已导入

try:
    import thop
except ImportError:
    thop = None


class BaseModel(nn.Module):
    """The BaseModel class serves as a base class for all the models in the Ultralytics YOLO family."""

    def __init__(self):
        super().__init__()
        self.requires_bboxes = False  # 添加标志，默认不需要bbox
        self._bbox_initialized = False  # 添加bbox初始化标志

    def forward(self, x, *args, **kwargs):
        """
        Perform forward pass of the model for either training or inference.

        If x is a dict, calculates and returns the loss for training. Otherwise, returns predictions for inference.

        Args:
            x (torch.Tensor | dict): Input tensor for inference, or dict with image tensor and labels for training.
            *args (Any): Variable length argument list.
            **kwargs (Any): Arbitrary keyword arguments.

        Returns:
            (torch.Tensor): Loss if x is a dict (training), or network predictions (inference).
        """
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None, edge_bboxes=None):
        """
        Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool):  Print the computation time of each layer if True, defaults to False.
            visualize (bool): Save the feature maps of the model if True, defaults to False.
            augment (bool): Augment image during prediction, defaults to False.
            embed (list, optional): A list of feature vectors/embeddings to return.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed, edge_bboxes=edge_bboxes)

    def _predict_once(self, x, profile=False, visualize=False, embed=None, edge_bboxes=None):
        """
        Perform a single prediction on a single image.

        Args:
            x (torch.Tensor): The input image.
            profile (bool): Whether to profile the prediction.
            visualize (bool): Whether to visualize the prediction.
            embed (list, optional): A list of feature vectors to embed. Defaults to None.
            edge_bboxes (list, optional): List of bboxes for edge feature generation.
        """
        # 在前向传播开始时，从批次数据中获取 bboxes 并存入 global_state
        # 这是正确的时机，因为此时代码已在主进程中执行
        if edge_bboxes:
            global_state.store_feature('current_batch_norm_bboxes', edge_bboxes)
            # 若当前无有效掩膜，基于传入的边界框与输入尺寸即时生成矩形掩膜（主进程内生效）
            try:
                existing_masks = global_state.get_feature('current_batch_masks')
                has_valid_masks = False
                if isinstance(existing_masks, list):
                    has_valid_masks = any(isinstance(m, torch.Tensor) for m in existing_masks)
                elif isinstance(existing_masks, torch.Tensor):
                    has_valid_masks = True
                if not has_valid_masks and isinstance(edge_bboxes, (list, tuple)):
                    B, _, H, W = x.shape
                    gen_masks = []
                    for i in range(B):
                        mask = torch.zeros(1, H, W, dtype=torch.float32, device=x.device)
                        try:
                            boxes_i = edge_bboxes[i] if i < len(edge_bboxes) else None
                            if isinstance(boxes_i, torch.Tensor) and boxes_i.numel() > 0:
                                for bb in boxes_i:
                                    cx, cy, bw, bh = bb.tolist()
                                    x1 = int(max((cx - bw / 2.0) * W, 0))
                                    y1 = int(max((cy - bh / 2.0) * H, 0))
                                    x2 = int(min((cx + bw / 2.0) * W, W - 1))
                                    y2 = int(min((cy + bh / 2.0) * H, H - 1))
                                    if x2 >= x1 and y2 >= y1:
                                        mask[:, y1:y2 + 1, x1:x2 + 1] = 1.0
                        except Exception:
                            pass
                        gen_masks.append(mask)
                    global_state.store_feature('current_batch_masks', gen_masks)
                    global_state.store_feature('current_batch_masks_origin', 'bbox')
            except Exception:
                pass

        # 移除强制的首层预调用，避免重复前向与潜在副作用。
        # 首层模块会在下面的 for 循环中按正常路径执行并产生所需副作用（如写入 global_state）。

        y, dt, embeddings = [], [], []  # outputs
        out = []  # 🔧 YOLOv5-FT 风格：收集检测头输出
        
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if embed and m.i in embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
            
            # 🔧 YOLOv5-FT 风格：收集检测头输出
            if hasattr(m, '__class__') and m.__class__.__name__ in ('Detect', 'FTInfer'):
                if self.training:
                    # 训练模式：扩展原始预测列表
                    # x 是列表 [P3, P4, P5]
                    if isinstance(x, list):
                        out.extend(x)
                    else:
                        out.append(x)
                else:
                    # 推理模式：追加元组
                    # x 是元组 (inference_output, raw_predictions)
                    out.append(x)
        
        # 🔧 YOLOv5-FT 风格：处理检测头输出
        if len(out) > 0:
            if self.training:
                # 训练模式：out 是扁平列表 [detect_P3, ..., ftinfer_P3, ...]
                return out
            else:
                # 推理模式：out 是元组列表 [(inference_detect, raw_detect), (inference_ftinfer, raw_ftinfer)]
                # 参考 YOLOv5-FT，只返回 Detect 头的推理输出用于 NMS
                # 找到 Detect 头的输出
                for item in out:
                    if isinstance(item, tuple) and len(item) >= 2:
                        # 检查是否是 Detect 头（通过输出形状判断）
                        inference_output = item[0]
                        # Detect 头的推理输出应该是解码后的张量或列表
                        # 返回第一个找到的 Detect 头输出（通常就是第一个）
                        return inference_output
                
                # 如果没有找到合适的输出，返回第一个
                if len(out) > 0 and isinstance(out[0], tuple):
                    return out[0][0]
                return out[0] if len(out) > 0 else x
        
        # 否则返回最后的输出（兼容性）
        return x

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference."""
        LOGGER.warning(
            f"WARNING ⚠️ {self.__class__.__name__} does not support 'augment=True' prediction. "
            f"Reverting to single-scale prediction."
        )
        return self._predict_once(x)

    def _profile_one_layer(self, m, x, dt):
        """
        Profile the computation time and FLOPs of a single layer of the model on a given input. Appends the results to
        the provided list.

        Args:
            m (nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.

        Returns:
            None
        """
        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        flops = thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0] / 1e9 * 2 if thop else 0  # GFLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        """
        Fuse the `Conv2d()` and `BatchNorm2d()` layers of the model into a single layer, in order to improve the
        computation efficiency.

        Returns:
            (nn.Module): The fused model is returned.
        """
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepVGGDW):
                    m.fuse()
                    m.forward = m.forward_fuse
            self.info(verbose=verbose)

        return self

    def is_fused(self, thresh=10):
        """
        Check if the model has less than a certain threshold of BatchNorm layers.

        Args:
            thresh (int, optional): The threshold number of BatchNorm layers. Default is 10.

        Returns:
            (bool): True if the number of BatchNorm layers in the model is less than the threshold, False otherwise.
        """
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
        return sum(isinstance(v, bn) for v in self.modules()) < thresh  # True if < 'thresh' BatchNorm layers in model

    def info(self, detailed=False, verbose=True, imgsz=640):
        """
        Prints model information.

        Args:
            detailed (bool): if True, prints out detailed information about the model. Defaults to False
            verbose (bool): if True, prints out the model information. Defaults to False
            imgsz (int): the size of the image that the model will be trained on. Defaults to 640
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        """
        Applies a function to all the tensors in the model that are not parameters or registered buffers.

        Args:
            fn (function): the function to apply to the model

        Returns:
            (BaseModel): An updated BaseModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]  # Detect()
        if isinstance(m, Detect):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        """
        Load the weights into the model.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress. Defaults to True.
        """
        model = weights["model"] if isinstance(weights, dict) else weights  # torchvision models are not dicts
        csd = model.float().state_dict()  # checkpoint state_dict as FP32
        csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(csd, strict=False)  # load
        if verbose:
            LOGGER.info(f"Transferred {len(csd)}/{len(self.model.state_dict())} items from pretrained weights")

    def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        # 从 batch 中提取 edge_bboxes 并传递给 forward
        #preds = self.forward(batch["img"]) if preds is None else preds
        edge_bboxes = batch.get('edge_bboxes', None)
        preds = self.forward(batch["img"], edge_bboxes=edge_bboxes) if preds is None else preds
        
        # ✅ 双检测头处理已在v8DetectionLoss.__call__中完成
        # preds = [Detect_P3, Detect_P4, Detect_P5, FTInfer_P3, FTInfer_P4, FTInfer_P5]
        # 损失函数会自动只使用Detect头的前3个，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
        return self.criterion(preds, batch)

    def init_criterion(self):
        """Initialize the loss criterion for the BaseModel."""
        raise NotImplementedError("compute_loss() needs to be implemented by task heads")


class DetectionModel(BaseModel):
    """YOLOv8 detection model."""

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):  # model, input channels, number of classes
        """Initialize the YOLOv8 detection model with the given config and parameters."""
        super().__init__()
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.inplace = self.yaml.get("inplace", True)

        # Build strides for all detection heads
        detect_modules = []
        for i, module in enumerate(self.model):
            if isinstance(module, (Detect, FTInfer)):
                detect_modules.append((i, module))
        
        print(f"\n🔍 [_predict_once] 检测到 {len(detect_modules)} 个检测模块:")
        for i, m in detect_modules:
            print(f"   - 层{i}: {m.__class__.__name__}, 当前stride={m.stride}")
        
        if detect_modules:
            s = 256  # 2x min stride
            for i, m in detect_modules:
                m.inplace = self.inplace
            
            # 🔧 YOLOv5-FT 风格：检查检测头是否已经有 stride
            first_detect = detect_modules[0][1]
            need_compute_stride = (first_detect.stride.sum() == 0)
            
            if need_compute_stride:
                # Stride 未设置，需要计算
                last_idx, last_m = detect_modules[-1]
                forward = lambda x: self.forward(x)[0] if isinstance(last_m, (Segment, Pose, OBB)) else self.forward(x)
                
                # 🔧 关键修复：保持train模式计算stride（避免eval模式返回推理格式）
                # 双检测头模型在eval模式会返回复杂的tuple结构，导致stride计算错误
                was_training = self.training
                if not was_training:
                    self.train()  # 强制train模式
                
                try:
                    with torch.no_grad():
                        dummy_out = forward(torch.zeros(1, ch, s, s))
                        
                        # 🔧 修复：处理不同的输出格式
                        if isinstance(dummy_out, (list, tuple)) and len(dummy_out) >= 3:
                            # 训练格式：list of tensors
                            # 对于双检测头：[Detect_P3, Detect_P4, Detect_P5, FTInfer_P3, FTInfer_P4, FTInfer_P5]
                            # 只取前3个（Detect头的输出）来计算stride
                            detect_outs = dummy_out[:3]
                            
                            # 验证输出尺寸是否合理
                            stride_list = []
                            for x in detect_outs:
                                if isinstance(x, torch.Tensor) and x.dim() >= 2:
                                    computed_stride = s / x.shape[-2]
                                    stride_list.append(computed_stride)
                            
                            if len(stride_list) == 3:
                                stride_tensor = torch.tensor(stride_list)
                                print(f"🔧 [stride计算] 动态计算stride: {stride_tensor}")
                                print(f"   基于输出尺寸: {[x.shape for x in detect_outs]}")
                            else:
                                # 回退到标准值
                                print(f"⚠️  [stride计算] 输出尺寸异常，使用标准stride")
                                stride_tensor = torch.tensor([8., 16., 32.])
                        else:
                            # 异常格式，使用标准值
                            print(f"⚠️  [stride计算] 输出格式异常: {type(dummy_out)}")
                            print(f"   使用YOLOv8标准stride: [8., 16., 32.]")
                            stride_tensor = torch.tensor([8., 16., 32.])
                    
                    # Set stride for all detection modules (使用 clone 避免共享)
                    for i, m in detect_modules:
                        m.stride = stride_tensor.clone()
                        print(f"🔧 [_predict_once] 设置 {m.__class__.__name__} (层{i}) stride = {m.stride}")
                    
                    # 恢复原来的训练状态
                    if was_training:
                        self.train()
                    else:
                        self.eval()
                except Exception as e:
                    if 'Not implemented on the CPU' in str(
                            e) or 'Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)' in str(
                        e) or 'CUDA tensor' in str(e) or 'is_cuda()' in str(e) or "Cannot find backend for cpu" in str(e):
                        self.model.to(torch.device('cuda'))
                        was_training = self.training
                        self.eval()
                        
                        with torch.no_grad():
                            dummy_out = forward(torch.zeros(2, ch, s, s).to(torch.device('cuda')))
                            
                            # 🔧 修复：eval模式下可能返回单个tensor而不是list
                            if isinstance(dummy_out, (list, tuple)) and len(dummy_out) >= 3:
                                detect_outs = dummy_out[:3]
                                stride_tensor = torch.tensor([s / x.shape[-2] for x in detect_outs])
                                print(f"🔧 [stride计算 CUDA] 使用训练格式输出: {[x.shape for x in detect_outs]}")
                            else:
                                print(f"⚠️  [stride计算 CUDA] eval模式返回单个tensor，使用默认stride")
                                stride_tensor = torch.tensor([8., 16., 32.])
                        
                        # Set stride for all detection modules (使用 clone 避免共享)
                        for i, m in detect_modules:
                            m.stride = stride_tensor.clone()
                            print(f"🔧 [_predict_once CUDA] 设置 {m.__class__.__name__} (层{i}) stride = {m.stride}")
                        
                        if was_training:
                            self.train()
                    else:
                        # 若仍失败，退回默认 stride，避免初始化中断
                        try:
                            if was_training:
                                self.train()
                        except Exception:
                            pass
                        
                        # 使用默认 stride
                        default_stride = torch.tensor([8., 16., 32.])
                        for i, m in detect_modules:
                            m.stride = default_stride.clone()
                            print(f"🔧 [_predict_once DEFAULT] 设置 {m.__class__.__name__} (层{i}) stride = {m.stride}")
            else:
                # Stride 已设置（YOLOv5-FT 风格），直接使用
                LOGGER.info(f"✅ Detect head已有stride: {first_detect.stride}，跳过计算")
            
            # 使用第一个Detect头的stride作为模型的stride（而不是last_m）
            # 优先使用Detect头，因为它是标准检测头
            model_stride_source = None
            for i, m in detect_modules:
                if m.__class__.__name__ == 'Detect':
                    model_stride_source = m
                    break
            if model_stride_source is None:
                model_stride_source = detect_modules[-1][1]  # fallback to last module
            
            self.stride = model_stride_source.stride
            
            # 🔧 修复：对所有检测头调用bias_init，而不只是last_m
            for i, m in detect_modules:
                if hasattr(m, 'bias_init'):
                    m.bias_init()
        else:
            self.stride = torch.Tensor([32])  # default stride for i.e. RTDETR

        # Init weights, biases
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference and train outputs."""
        if getattr(self, "end2end", False):
            LOGGER.warning(
                "WARNING ⚠️ End2End model does not support 'augment=True' prediction. "
                "Reverting to single-scale prediction."
            )
            return self._predict_once(x)
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]  # forward
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, -1), None  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation)."""
        p[:, :4] /= scale  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails."""
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        g = sum(4**x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))  # indices
        y[0] = y[0][..., :-i]  # large
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][..., i:]  # small
        return y

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        # 🔍 调试：打印所有检测头的 stride
        print(f"\n🔍 [init_criterion] 检查检测头 stride:")
        for i, m in enumerate(self.model):
            if m.__class__.__name__ in ('Detect', 'FTInfer'):
                print(f"   - {m.__class__.__name__} (层{i}): stride = {m.stride}")
        print(f"   - DetectionModel.stride: {self.stride}")
        
        # 🔧 关键修复：确保 Detect 和 FTInfer 头有正确的 stride
        detect_head = None
        ftinfer_head = None
        for m in self.model:
            if m.__class__.__name__ == 'Detect':
                detect_head = m
            elif m.__class__.__name__ == 'FTInfer':
                ftinfer_head = m
        
        # 修复 Detect 头的 stride
        if detect_head is not None:
            # 检查 stride 是否正确
            if detect_head.stride.numel() != 3 or detect_head.stride.sum() == 0:
                print(f"⚠️ Detect头stride异常，需要修复")
                # 使用默认 stride
                detect_head.stride = torch.tensor([8.0, 16.0, 32.0], device=detect_head.stride.device)
                print(f"   ✅ 修复为默认stride: {detect_head.stride}")
        
        # 🔧 修复 FTInfer 头的 stride（与Detect保持一致）
        if ftinfer_head is not None:
            target_stride = torch.tensor([8.0, 16.0, 32.0])
            # 检查stride是否异常（不是3个值，或者不等于[8,16,32]）
            stride_is_wrong = (ftinfer_head.stride.numel() != 3 or 
                              ftinfer_head.stride.sum() == 0 or 
                              not torch.allclose(ftinfer_head.stride.float(), target_stride))
            
            if stride_is_wrong:
                print(f"⚠️ FTInfer头stride异常，需要修复")
                # 使用与Detect相同的 stride
                ftinfer_head.stride = target_stride.to(ftinfer_head.stride.device)
                print(f"   ✅ 修复为默认stride: {ftinfer_head.stride}")
        
        # ✅ 检查是否使用单头傅里叶设计 (DetectWithFourier, YOLOv5-FT style)
        has_detect_with_fourier = any(m.__class__.__name__ == 'DetectWithFourier' for m in self.model)
        
        if has_detect_with_fourier:
            try:
                from ultralytics.utils.unified_fourier_loss import UnifiedFourierDetectionLoss
                
                # 从args获取配置（使用YOLOv5-FT推荐值）
                ft_num = getattr(self.args, "ft_num", 4)
                ft_xy_weight = getattr(self.args, "ft_xy_weight", 0.1)      # 🔧 YOLOv5-FT: 0.1
                ft_coef_weight = getattr(self.args, "ft_coef_weight", 0.004) # 🔧 YOLOv5-FT: 0.004
                
                print(f"✅ [DetectionModel] 使用统一单头傅里叶损失 (YOLOv5-FT风格):")
                print(f"   - ft_num: {ft_num}")
                print(f"   - ft_xy_weight: {ft_xy_weight}")
                print(f"   - ft_coef_weight: {ft_coef_weight}")
                print(f"   🎯 单头设计优势：无梯度冲突，训练稳定")
                
                return UnifiedFourierDetectionLoss(
                    self,
                    ft_num=ft_num,
                    ft_xy_weight=ft_xy_weight,
                    ft_coef_weight=ft_coef_weight
                )
            except ImportError as e:
                print(f"⚠️  [DetectionModel] 统一傅里叶损失导入失败: {e}")
                print(f"   回退到标准v8DetectionLoss")
        
        # ✅ 检查是否有FTInfer头（双头设计，旧版）
        has_ftinfer = any(m.__class__.__name__ == 'FTInfer' for m in self.model)
        
        if has_ftinfer:
            try:
                # 🔧 使用旧版傅里叶损失函数（简单有效，已验证0.612）
                from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss
                
                # 🔧 优先从FTInfer头读取权重，如果没有则从args读取
                ftinfer_head = None
                for m in self.model:
                    if m.__class__.__name__ == 'FTInfer':  # 🔧 修复：检查类名而不是属性
                        ftinfer_head = m
                        break
                
                if ftinfer_head:
                    ft_xy_weight = getattr(ftinfer_head, 'ft_xy_weight', 25.0)  # 从FTInfer头读取（默认results29配置）
                    ft_coef_weight = getattr(ftinfer_head, 'ft_coef_weight', 1.0)  # 从FTInfer头读取（默认results29配置）
                    n_loop = getattr(ftinfer_head, 'n_loop', 8)
                    ec = getattr(ftinfer_head, 'ec', 0.1)
                else:
                    # 回退到args (results29配置)
                    ft_xy_weight = getattr(self.args, "ft_xy_weight", 25.0)  # results29: 25.0
                    ft_coef_weight = getattr(self.args, "ft_coef_weight", 1.0)  # results29: 1.0
                    n_loop = getattr(self.args, "n_loop", 8)
                    ec = getattr(self.args, "ec", 0.1)
                
                use_gradient_stop = getattr(self.args, "use_gradient_stop", False)  # 默认False
                
                print(f"✅ [DetectionModel] 启用改进的傅里叶损失 (end_to_end_fourier_loss_improved)")
                print(f"   - 简单有效的实现（已验证results3: 0.612）")
                print(f"   - 适合YOLOv8的anchor-free特性")
                print(f"   - ft_coef_weight: {ft_coef_weight}, ft_xy_weight: {ft_xy_weight}")
                print(f"   - n_loop: {n_loop}, use_gradient_stop: {use_gradient_stop}")
                
                return ImprovedFourierDetectionLoss(
                    self,
                    tal_topk=10,
                    ft_coef_weight=ft_coef_weight,
                    ft_xy_weight=ft_xy_weight,
                    n_loop=n_loop,
                    ec=ec,
                    ppe_optimization=True,
                    use_gradient_stop=use_gradient_stop
                )
            except ImportError as e:
                print(f"⚠️  [DetectionModel] 改进的傅里叶损失导入失败: {e}")
                print(f"   回退到标准v8DetectionLoss")
        
        # 检查是否使用EdgeAwareFTDetect头（旧版本）
        detect_head = self.model[-1] if self.model else None
        use_shape_aware_loss = isinstance(detect_head, (EdgeAwareFTDetect,)) if detect_head else False
        
        # 也检查传统的边缘感知损失设置
        use_edge_loss = getattr(self, "use_edge_loss", False) or getattr(self.args, "use_edge_loss", False)
        
        if use_shape_aware_loss:
            try:
                from ultralytics.utils.shape_aware_loss import EdgeAwareDetectionLoss
                ft_coef_weight = getattr(self.args, "ft_coef_weight", 1.0)
                rotation_loops = getattr(self.args, "rotation_loops", 8)
                print(f"[DetectionModel] 启用边缘感知损失: ft_coef_weight={ft_coef_weight}")
                return EdgeAwareDetectionLoss(self, 
                                             ft_coef_weight=ft_coef_weight, 
                                             rotation_loops=rotation_loops)
            except ImportError as e:
                print(f"[DetectionModel] 边缘感知损失导入失败，回退到标准损失: {e}")
        
        elif use_edge_loss:
            try:
                from ultralytics.utils.enhanced_loss import EdgeAwareDetectionLoss
                edge_weight = getattr(self.args, "edge_weight", 0.5)
                fourier_weight = getattr(self.args, "fourier_weight", 0.3)
                print(f"[DetectionModel] 启用边缘感知损失: edge_weight={edge_weight}, fourier_weight={fourier_weight}")
                return EdgeAwareDetectionLoss(self, edge_weight=edge_weight, fourier_weight=fourier_weight)
            except ImportError as e:
                print(f"[DetectionModel] 边缘感知损失导入失败，回退到标准损失: {e}")
            
        # 检查是否启用遮挡鲁棒性训练

            
        # 🔧 双检测头架构：确保 v8DetectionLoss 使用正确的 Detect 头
        # 问题：v8DetectionLoss 会访问 model.model[-1]，如果是双检测头，可能是 FTInfer
        # 解决：检测是否有多个检测头，如果有，临时调整让 Detect 头成为最后一个
        if not getattr(self, "end2end", False):
            # 检查是否有双检测头（Detect + FTInfer）
            detect_modules = [(i, m) for i, m in enumerate(self.model) 
                              if m.__class__.__name__ in ('Detect', 'FTInfer')]
            
            if len(detect_modules) >= 2:
                # 找到 Detect 头和 FTInfer 头的索引
                detect_idx = None
                ftinfer_idx = None
                
                for idx, module in detect_modules:
                    if module.__class__.__name__ == 'Detect':
                        detect_idx = idx
                    elif module.__class__.__name__ == 'FTInfer':
                        ftinfer_idx = idx
                
                # 如果 FTInfer 在 Detect 之后，临时交换它们
                if detect_idx is not None and ftinfer_idx is not None and ftinfer_idx > detect_idx:
                    print(f"⚠️  检测到双检测头: Detect(索引{detect_idx}) + FTInfer(索引{ftinfer_idx})")
                    print(f"   临时调整顺序以确保 v8DetectionLoss 使用 Detect 头")
                    
                    # 临时交换
                    self.model[detect_idx], self.model[ftinfer_idx] = self.model[ftinfer_idx], self.model[detect_idx]
                    
                    # 初始化 loss
                    criterion = v8DetectionLoss(self)
                    
                    # 恢复原顺序
                    self.model[detect_idx], self.model[ftinfer_idx] = self.model[ftinfer_idx], self.model[detect_idx]
                    
                    return criterion
        
        # 标准单检测头或 E2E 模式
        return E2EDetectLoss(self) if getattr(self, "end2end", False) else v8DetectionLoss(self)

    def add_fourier_head(self, ft_coef: int = 10, lamda: float = 1.0, d0: float = 2.0, ec: float = 0.3):
        """
        添加傅里叶推理头
        
        Args:
            ft_coef: 傅里叶系数的组数
            lamda: 形状/频域约束超参数
            d0: 与lamda配套的超参数
            ec: 系数缩放基线偏置
        """
        from ultralytics.nn.modules.head_fourier import FourierInfer
        
        # 获取当前模型的stride
        detect_layer = None
        for m in self.model.modules():
            if hasattr(m, 'stride'):
                detect_layer = m
                break
        
        if detect_layer is None:
            LOGGER.warning("未找到检测层，无法添加傅里叶头")
            return
        
        stride = detect_layer.stride.cpu().numpy().tolist()
        
        # 获取特征图通道数
        ch = []
        for m in self.model.modules():
            if hasattr(m, 'conv') and hasattr(m.conv, 'out_channels'):
                ch.append(m.conv.out_channels)
        
        # 创建傅里叶推理头
        fourier_head = FourierInfer(
            ft_coef=ft_coef,
            lamda=lamda,
            d0=d0,
            ch=ch[-3:],  # 使用最后3层的通道数
            stride=stride,
            ec=ec
        )
        
        # 将傅里叶头添加到模型中
        self.model.append(fourier_head)
        
        # 更新保存列表
        self.save.append(len(self.model) - 1)
        
        LOGGER.info(f"已添加傅里叶推理头，ft_coef={ft_coef}, lamda={lamda}, d0={d0}")

    def process_fourier_predictions(self, predictions):
        """
        处理傅里叶预测结果，进行遮挡检测和轮廓补全
        
        Args:
            predictions: 模型预测结果
            
        Returns:
            processed_predictions: 处理后的预测结果
        """
        from ultralytics.utils.fourier import (
            detect_occlusion_by_power_spectrum,
            complete_occluded_contour,
            fourier_contour_to_mask
        )
        
        processed_predictions = []
        
        for pred in predictions:
            if hasattr(pred, 'fourier_coeffs'):
                # 处理傅里叶系数
                fourier_coeffs = pred.fourier_coeffs
                
                # 检测遮挡
                is_occluded, occlusion_ratio = detect_occlusion_by_power_spectrum(
                    fourier_coeffs, threshold=0.1
                )
                
                if is_occluded:
                    LOGGER.info(f"检测到遮挡，遮挡程度: {occlusion_ratio:.3f}")
                    
                    # 补全被遮挡的轮廓
                    completed_coeffs = complete_occluded_contour(
                        fourier_coeffs, completion_method="interpolation"
                    )
                    
                    # 更新预测结果
                    pred.fourier_coeffs = completed_coeffs
                    pred.is_occluded = True
                    pred.occlusion_ratio = occlusion_ratio
                else:
                    pred.is_occluded = False
                    pred.occlusion_ratio = occlusion_ratio
                
                processed_predictions.append(pred)
            else:
                processed_predictions.append(pred)
        
        return processed_predictions

    def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions argument is ignored during loss calculation.
                                                    Loss is always calculated on raw model output.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        # Always recalculate predictions in training mode context for loss
        # This ensures we get the raw outputs needed by the criterion,
        # regardless of what 'preds' might be passed (e.g., decoded preds from validator).
        # 🔧 修复：临时切换到训练模式以获取原始预测
        was_training = self.training
        if not was_training:
            self.train()
            # 🔧 关键修复：仅在验证时冻结 BatchNorm，避免污染统计量
            # 训练时不冻结，让 BN 统计量正常更新
            # 这解决了 BN 统计量过期导致的指标波动问题
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()  # BN 层保持 eval 模式（仅验证时）
        
        raw_preds = self.forward(batch["img"], edge_bboxes=batch.get('edge_bboxes'))
        
        # 恢复原来的模式
        if not was_training:
            self.eval()

        # Ensure raw_preds is the list expected by the loss function.
        # Handle cases where model.forward might return a tuple in eval mode.
        # The standard detection loss expects a list of tensors [B, no, H, W].
        # Some custom heads might return (decoded_preds, raw_preds_list) or similar tuple.
        if isinstance(raw_preds, tuple):
             # Attempt to find the list of raw prediction tensors within the tuple.
             # Common patterns: last element, or second element if len is 2.
            if len(raw_preds) > 0 and isinstance(raw_preds[-1], list):
                 raw_preds_for_loss = raw_preds[-1]
            elif len(raw_preds) == 2 and isinstance(raw_preds[1], list):
                 raw_preds_for_loss = raw_preds[1]
            else:
                 # If unable to determine the correct element, raise an error.
                 raise TypeError(
                    f"Model forward pass returned a tuple, but the expected list of raw prediction tensors "
                    f"could not be identified. Tuple contents: {[type(p) for p in raw_preds]}"
                 )
        elif isinstance(raw_preds, list):
            # If it's already a list (e.g., during training forward pass or standard Detect head), use it directly
             raw_preds_for_loss = raw_preds
        else:
            # This indicates an unexpected output format from the model's forward pass
            raise TypeError(
                f"Model forward pass in loss calculation returned an unexpected type: {type(raw_preds)}. "
                f"Expected a list of tensors or a tuple containing a list of tensors."
            )

        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # - 标准 v8DetectionLoss: 只需要前3个(Detect头)
        # - ImprovedFourierDetectionLoss: 需要全部6个(Detect+FTInfer)
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            # 检查是否确实是双检测头场景
            detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
            if len(detect_modules) >= 2:
                # ✅ 检查损失函数类型，决定是否截断
                criterion_class_name = self.criterion.__class__.__name__ if hasattr(self.criterion, '__class__') else ''
                
                if 'Fourier' not in criterion_class_name:
                    # 标准v8DetectionLoss：只使用前3个(Detect头)
                    if not hasattr(self, '_dual_head_warned'):
                        print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                        self._dual_head_warned = True
                    raw_preds_for_loss = raw_preds_for_loss[:3]
                else:
                    # ImprovedFourierDetectionLoss：使用全部6个输出
                    if not hasattr(self, '_dual_head_fourier_warned'):
                        print("✅ 双检测头模型：使用全部6个输出(Detect+FTInfer)进行傅里叶损失计算")
                        self._dual_head_fourier_warned = True

        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数
        if hasattr(self.criterion, '__class__') and 'ShapeAware' in self.criterion.__class__.__name__:
            # 从原始预测中提取shape_results（如果有的话）
            shape_results = None
            if isinstance(raw_preds, tuple) and len(raw_preds) >= 2:
                shape_results = raw_preds[0] if isinstance(raw_preds[0], dict) else None
            
            return self.criterion(raw_preds_for_loss, batch, shape_results=shape_results)
        else:
            return self.criterion(raw_preds_for_loss, batch) # Pass the raw predictions list


class OBBModel(DetectionModel):
    """YOLOv8 Oriented Bounding Box (OBB) model."""

    def __init__(self, cfg="yolov8n-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 OBB model with given config and parameters."""
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the model."""
        return v8OBBLoss(self)


class SegmentationModel(DetectionModel):
    """YOLOv8 segmentation model."""

    def __init__(self, cfg="yolov8n-seg.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 segmentation model with given config and parameters."""
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the SegmentationModel."""
        return v8SegmentationLoss(self)


class PoseModel(DetectionModel):
    """YOLOv8 pose model."""

    def __init__(self, cfg="yolov8n-pose.yaml", ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        """Initialize YOLOv8 Pose model."""
        if not isinstance(cfg, dict):
            cfg = yaml_model_load(cfg)  # load model YAML
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg["kpt_shape"]):
            LOGGER.info(f"Overriding model.yaml kpt_shape={cfg['kpt_shape']} with kpt_shape={data_kpt_shape}")
            cfg["kpt_shape"] = data_kpt_shape
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the PoseModel."""
        return v8PoseLoss(self)


class ClassificationModel(BaseModel):
    """YOLOv8 classification model."""

    def __init__(self, cfg="yolov8n-cls.yaml", ch=3, nc=None, verbose=True):
        """Init ClassificationModel with YAML, channels, number of classes, verbose flag."""
        super().__init__()
        self._from_yaml(cfg, ch, nc, verbose)

    def _from_yaml(self, cfg, ch, nc, verbose):
        """Set YOLOv8 model configurations and define the model architecture."""
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        elif not nc and not self.yaml.get("nc", None):
            raise ValueError("nc not specified. Must specify nc in model.yaml or function arguments.")
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.stride = torch.Tensor([1])  # no stride constraints
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.info()

    @staticmethod
    def reshape_outputs(model, nc):
        """Update a TorchVision classification model to class count 'n' if required."""
        name, m = list((model.model if hasattr(model, "model") else model).named_children())[-1]  # last module
        if isinstance(m, Classify):  # YOLO Classify() head
            if m.linear.out_features != nc:
                m.linear = nn.Linear(m.linear.in_features, nc)
        elif isinstance(m, nn.Linear):  # ResNet, EfficientNet
            if m.out_features != nc:
                setattr(model, name, nn.Linear(m.in_features, nc))
        elif isinstance(m, nn.Sequential):
            types = [type(x) for x in m]
            if nn.Linear in types:
                i = len(types) - 1 - types[::-1].index(nn.Linear)  # last nn.Linear index
                if m[i].out_features != nc:
                    m[i] = nn.Linear(m[i].in_features, nc)
            elif nn.Conv2d in types:
                i = len(types) - 1 - types[::-1].index(nn.Conv2d)  # last nn.Conv2d index
                if m[i].out_channels != nc:
                    m[i] = nn.Conv2d(m[i].in_channels, nc, m[i].kernel_size, m[i].stride, bias=m[i].bias is not None)

    def init_criterion(self):
        """Initialize the loss criterion for the ClassificationModel."""
        return v8ClassificationLoss()


class RTDETRDetectionModel(DetectionModel):
    """
    RTDETR (Real-time DEtection and Tracking using Transformers) Detection Model class.

    This class is responsible for constructing the RTDETR architecture, defining loss functions, and facilitating both
    the training and inference processes. RTDETR is an object detection and tracking model that extends from the
    DetectionModel base class.

    Attributes:
        cfg (str): The configuration file path or preset string. Default is 'rtdetr-l.yaml'.
        ch (int): Number of input channels. Default is 3 (RGB).
        nc (int, optional): Number of classes for object detection. Default is None.
        verbose (bool): Specifies if summary statistics are shown during initialization. Default is True.

    Methods:
        init_criterion: Initializes the criterion used for loss calculation.
        loss: Computes and returns the loss during training.
        predict: Performs a forward pass through the network and returns the output.
    """

    def __init__(self, cfg="rtdetr-l.yaml", ch=3, nc=None, verbose=True):
        """
        Initialize the RTDETRDetectionModel.

        Args:
            cfg (str): Configuration file name or path.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes. Defaults to None.
            verbose (bool, optional): Print additional information during initialization. Defaults to True.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the RTDETRDetectionModel."""
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True)

    def loss(self, batch, preds=None):
        """
        Compute the loss for the given batch of data.

        Args:
            batch (dict): Dictionary containing image and label data.
            preds (torch.Tensor, optional): Precomputed model predictions. Defaults to None.

        Returns:
            (tuple): A tuple containing the total loss and main three losses in a tensor.
        """
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        img = batch["img"]
        # NOTE: preprocess gt_bbox and gt_labels to list.
        bs = len(img)
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["bboxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        preds = self.predict(img, batch=targets) if preds is None else preds
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if self.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
        else:
            dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

        dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

        loss = self.criterion(
            (dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )
        # NOTE: There are like 12 losses in RTDETR, backward with all losses but only show the main three losses.
        return sum(loss.values()), torch.as_tensor(
            [loss[k].detach() for k in ["loss_giou", "loss_class", "loss_bbox"]], device=img.device
        )

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None, edge_bboxes=None):
        """
        Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool, optional): If True, profile the computation time for each layer. Defaults to False.
            visualize (bool, optional): If True, save feature maps for visualization. Defaults to False.
            batch (dict, optional): Ground truth data for evaluation. Defaults to None.
            augment (bool, optional): If True, perform data augmentation during inference. Defaults to False.
            embed (list, optional): A list of feature vectors/embeddings to return.
            edge_bboxes (list, optional): List of bboxes for edge feature generation.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed, edge_bboxes=edge_bboxes)

    def _predict_once(self, x, profile=False, visualize=False, embed=None, edge_bboxes=None):
        """
        Perform a single prediction on a single image.

        Args:
            x (torch.Tensor): The input image.
            profile (bool): Whether to profile the prediction.
            visualize (bool): Whether to visualize the prediction.
            embed (list, optional): A list of feature vectors to embed. Defaults to None.
            edge_bboxes (list, optional): List of bboxes for edge feature generation.
        """
        # 在前向传播开始时，从批次数据中获取 bboxes 并存入 global_state
        # 这是正确的时机，因为此时代码已在主进程中执行
        if edge_bboxes:
            global_state.store_feature('current_batch_norm_bboxes', edge_bboxes)

        # 强制调用 GSCNN (模型索引为0的模块) 来生成并存储边缘特征
        # 这确保了无论YAML配置如何，边缘特征生成总是在模型主干前进行
        # 我们忽略其返回值，因为它通过 global_state 传递特征
        # 后续的 self.model(x) 循环会再次计算它，这虽然有微小冗余，但保证了兼容性
        if hasattr(self, 'model') and len(self.model) > 0 and 'GSCNN' in self.model[0].__class__.__name__:
             _ = self.model[0](x)

        y, dt, embeddings = [], [], []  # outputs
        detection_outputs = []  # 🔧 收集所有检测头的输出
        
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            
            # 🔧 收集检测头输出（Detect或FTInfer）
            if m.__class__.__name__ in ('Detect', 'FTInfer'):
                # 处理不同模式的返回格式
                if isinstance(x, tuple):
                    # 推理模式：(y, x) 或 (z, x)，取第二个元素（原始输出）
                    x_outputs = x[1] if len(x) > 1 else x[0]
                    if isinstance(x_outputs, list):
                        detection_outputs.extend(x_outputs)
                    else:
                        detection_outputs.append(x_outputs)
                elif isinstance(x, list):
                    # 训练模式：直接是list
                    detection_outputs.extend(x)
                else:
                    detection_outputs.append(x)
                    
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if embed and m.i in embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        
        # 🔧 如果有多个检测头，返回所有输出；否则返回最后一个
        if len(detection_outputs) > 3:
            return detection_outputs  # 双头模型：返回所有检测头输出
        elif detection_outputs:
            return detection_outputs  # 单头模型：返回3个尺度
        else:
            return x  # 无检测头：返回最后输出


class WorldModel(DetectionModel):
    """YOLOv8 World Model."""

    def __init__(self, cfg="yolov8s-world.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 world model with given config and parameters."""
        self.txt_feats = torch.randn(1, nc or 80, 512)  # features placeholder
        self.clip_model = None  # CLIP model placeholder
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def set_classes(self, text, batch=80, cache_clip_model=True):
        """Set classes in advance so that model could do offline-inference without clip model."""
        try:
            import clip
        except ImportError:
            check_requirements("git+https://github.com/ultralytics/CLIP.git")
            import clip

        if (
            not getattr(self, "clip_model", None) and cache_clip_model
        ):  # for backwards compatibility of models lacking clip_model attribute
            self.clip_model = clip.load("ViT-B/32")[0]
        model = self.clip_model if cache_clip_model else clip.load("ViT-B/32")[0]
        device = next(model.parameters()).device
        text_token = clip.tokenize(text).to(device)
        txt_feats = [model.encode_text(token).detach() for token in text_token.split(batch)]
        txt_feats = txt_feats[0] if len(txt_feats) == 1 else torch.cat(txt_feats, dim=0)
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        self.txt_feats = txt_feats.reshape(-1, len(text), txt_feats.shape[-1])
        self.model[-1].nc = len(text)

    def predict(self, x, profile=False, visualize=False, txt_feats=None, augment=False, embed=None, edge_bboxes=None):
        """
        Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool, optional): If True, profile the computation time for each layer. Defaults to False.
            visualize (bool, optional): If True, save feature maps for visualization. Defaults to False.
            txt_feats (torch.Tensor): The text features, use it if it's given. Defaults to None.
            augment (bool, optional): If True, perform data augmentation during inference. Defaults to False.
            embed (list, optional): A list of feature vectors/embeddings to return.
            edge_bboxes (list, optional): List of bboxes for edge feature generation.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        txt_feats = (self.txt_feats if txt_feats is None else txt_feats).to(device=x.device, dtype=x.dtype)
        if len(txt_feats) != len(x):
            txt_feats = txt_feats.repeat(len(x), 1, 1)
        ori_txt_feats = txt_feats.clone()
        y, dt, embeddings = [], [], []  # outputs
        for m in self.model:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if isinstance(m, C2fAttn):
                x = m(x, txt_feats)
            elif isinstance(m, WorldDetect):
                x = m(x, ori_txt_feats)
            elif isinstance(m, ImagePoolingAttn):
                txt_feats = m(x, txt_feats)
            else:
                x = m(x)  # run

            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if embed and m.i in embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"], txt_feats=batch["txt_feats"])
        return self.criterion(preds, batch)


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Function generates the YOLO network's final layer."""
        y = [module(x, augment, profile, visualize)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, HW, C)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def temporary_modules(modules=None, attributes=None):
    """
    Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code,
    where you've moved a module from one location to another, but you still want to support the old import
    paths for backwards compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.
        attributes (dict, optional): A dictionary mapping old module attributes to new module attributes.

    Example:
        ```python
        with temporary_modules({"old.module": "new.module"}, {"old.module.attribute": "new.module.attribute"}):
            import old.module  # this will now import new.module
            from old.module import attribute  # this will now import new.module.attribute
        ```

    Note:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if modules is None:
        modules = {}
    if attributes is None:
        attributes = {}
    import sys
    from importlib import import_module

    try:
        # Set attributes in sys.modules under their old name
        for old, new in attributes.items():
            old_module, old_attr = old.rsplit(".", 1)
            new_module, new_attr = new.rsplit(".", 1)
            setattr(import_module(old_module), old_attr, getattr(import_module(new_module), new_attr))

        # Set modules in sys.modules under their old name
        for old, new in modules.items():
            sys.modules[old] = import_module(new)

        yield
    finally:
        # Remove the temporary module paths
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


def torch_safe_load(weight):
    """
    Attempts to load a PyTorch model with the torch.load() function. If a ModuleNotFoundError is raised, it catches the
    error, logs a warning message, and attempts to install the missing module via the check_requirements() function.
    After installation, the function again attempts to load the model using torch.load().

    Args:
        weight (str): The file path of the PyTorch model.

    Returns:
        (dict): The loaded PyTorch model.
    """
    from ultralytics.utils.downloads import attempt_download_asset

    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)  # search online if missing locally
    try:
        with temporary_modules(
            modules={
                "ultralytics.yolo.utils": "ultralytics.utils",
                "ultralytics.yolo.v8": "ultralytics.models.yolo",
                "ultralytics.yolo.data": "ultralytics.data",
            },
            attributes={
                "ultralytics.nn.modules.block.Silence": "torch.nn.Identity",  # YOLOv9e
                "ultralytics.nn.tasks.YOLOv10DetectionModel": "ultralytics.nn.tasks.DetectionModel",  # YOLOv10
            },
        ):
            ckpt = torch.load(file, map_location="cpu")

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name == "models":
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained "
                    f"with https://github.com/ultralytics/yolov5.\nThis model is NOT forwards compatible with "
                    f"YOLOv8 at https://github.com/ultralytics/ultralytics."
                    f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                    f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolov8n.pt'"
                )
            ) from e
        LOGGER.warning(
            f"WARNING ⚠️ {weight} appears to require '{e.name}', which is not in Ultralytics requirements."
            f"\nAutoInstall will run now for '{e.name}' but this feature will be removed in the future."
            f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
            f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolov8n.pt'"
        )
        check_requirements(e.name)  # install missing module
        ckpt = torch.load(file, map_location="cpu")

    if not isinstance(ckpt, dict):
        # File is likely a YOLO instance saved with i.e. torch.save(model, "saved_model.pt")
        LOGGER.warning(
            f"WARNING ⚠️ The file '{weight}' appears to be improperly saved or formatted. "
            f"For optimal results, use model.save('filename.pt') to correctly save YOLO models."
        )
        ckpt = {"model": ckpt.model}

    return ckpt, file  # load


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    """Loads an ensemble of models weights=[a,b,c] or a single model weights=[a] or weights=a."""
    ensemble = Ensemble()
    for w in weights if isinstance(weights, list) else [weights]:
        ckpt, w = torch_safe_load(w)  # load ckpt
        args = {**DEFAULT_CFG_DICT, **ckpt["train_args"]} if "train_args" in ckpt else None  # combined args
        model = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

        # Model compatibility updates
        model.args = args  # attach args to model
        model.pt_path = w  # attach *.pt file path to model
        model.task = guess_model_task(model)
        if not hasattr(model, "stride"):
            model.stride = torch.tensor([32.0])

        # Append
        ensemble.append(model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval())  # model in eval mode

    # Module updates
    for m in ensemble.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model
    if len(ensemble) == 1:
        return ensemble[-1]

    # Return ensemble
    LOGGER.info(f"Ensemble created with {weights}\n")
    for k in "names", "nc", "yaml":
        setattr(ensemble, k, getattr(ensemble[0], k))
    ensemble.stride = ensemble[int(torch.argmax(torch.tensor([m.stride.max() for m in ensemble])))].stride
    assert all(ensemble[0].nc == m.nc for m in ensemble), f"Models differ in class counts {[m.nc for m in ensemble]}"
    return ensemble


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    """Loads a single model weights."""
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get("train_args", {}))}  # combine model and default args, preferring model args
    model = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

    # Model compatibility updates
    model.args = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}  # attach args to model
    model.pt_path = weight  # attach *.pt file path to model
    model.task = guess_model_task(model)
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


def parse_model(d, ch, verbose=True):  # model_dict, input_channels(3)
    """Parse a YOLO model.yaml dictionary into a PyTorch model."""
    import ast

    # Args
    max_channels = float("inf")
    nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
    # 使 YAML 顶层自定义参数可在 args 字符串替换时被解析
    ft_num = d.get("ft_num")  # 🔧 添加 ft_num 支持（用于 DetectWithFourier）
    ft_coef = d.get("ft_coef")
    lamda = d.get("lamda")
    d0 = d.get("d0")
    ec = d.get("ec")
    
    # 特征可视化配置
    feature_viz_config = d.get("feature_visualization", {})
    viz_enabled = feature_viz_config.get("enabled", False)
    viz_save_dir = feature_viz_config.get("save_dir", "feature_viz_output")
    viz_save_steps = feature_viz_config.get("save_every_n_steps", 10)
    viz_modules = feature_viz_config.get("modules", {})
    
    # 如果启用了可视化，初始化全局可视化器
    if viz_enabled:
        try:
            from ultralytics.utils.feature_visualizer import enable_feature_visualization
            enable_feature_visualization(
                save_dir=viz_save_dir,
                save_every_n_steps=viz_save_steps,
                modules=viz_modules
            )
            print(f"✅ 特征可视化已从YAML配置启用: {viz_save_dir}")
        except ImportError:
            print("⚠️ 特征可视化模块导入失败")
    
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    if scales:
        scale = d.get("scale")
        if not scale:
            scale = tuple(scales.keys())[0]
            LOGGER.warning(f"WARNING ⚠️ no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        Conv.default_act = eval(act)  # redefine default activation, i.e. Conv.default_act = nn.SiLU()
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = getattr(torch.nn, m[3:]) if "nn." in m else globals()[m]  # get module
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in {
            Classify,
            Conv,
            ConvTranspose,
            GhostConv,
            Bottleneck,
            GhostBottleneck,
            SPP,
            SPPF,
            DWConv,
            Focus,
            BottleneckCSP,
            C1,
            C2,
            C2f,
            RepNCSPELAN4,
            ELAN1,
            ADown,
            AConv,
            SPPELAN,
            C2fAttn,
            C3,
            C3TR,
            C3Ghost,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            RepC3,
            PSA,
            SCDown,
            C2fCIB,
            VoVGSCSP, 
            VoVGSCSPC, 
            GSConv,
            SPDConv,
            OptimizedGSCNN,
            EdgeFusion,
            OptimizedGSCNN_edge,
            
        }:
            c1, c2 = ch[f], args[0]
            if c2 != nc:  # if c2 not equal to number of classes (i.e. for Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
         
            if m is C2fAttn:
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)  # embed channels
                args[2] = int(
                    max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2]
                )  # num heads

            args = [c1, c2, *args[1:]]
            if m in {BottleneckCSP, C1, C2, C2f, C2fAttn, C3, C3TR, C3Ghost, C3x, RepC3, C2fCIB}:
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is AIFI:
            args = [ch[f], *args]
        elif m in {CoordAtt}:
            args=[ch[f],*args]
        

        elif m is space_to_depth:
            c2 = 4 * ch[f]
        elif m in {HGStem, HGBlock}:
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)  # number of repeats
                n = 1
      
    


        elif m is ResNetLayer: #SPD修改前
            c2 = args[1] if args[3] else args[1] * 4
        # elif m is ResNetLayer: #SPD修改后
        #     args=[ch[f]]        #SPD修改后
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2= sum(ch[x] for x in f)
        elif m is EdgeGuidedFusion:
            # EdgeGuidedFusion: 接收 neck_feat，从global_state获取edge_feat
            # 输出通道数等于neck特征的通道数
            c2 = ch[f]  # 输出通道数 = Neck通道数
            # args = [c_neck, c_edge, reduction, upsample_factor]
            # 修正c_neck为实际的通道数（已缩放）
            args[0] = ch[f]  # 第一个参数是c_neck，替换为实际通道数

     
        elif m in {Detect, DetectWithFourier, WorldDetect, Segment, Pose, OBB, ImagePoolingAttn, v10Detect, FTDetect, EdgeAwareFTDetect, FTInfer}:
            args.append([ch[x] for x in f])
            # if isinstance(args[1], int ):  #SPD添加后续可删
            #     args[1]=[list(range(args[1]*2))]*len(f) #SPD添加可删
            if m is Segment:
                # args[3] = make_divisible(args[3]*gw, ch_mul)
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
        elif m is FTInfer:
            # FT推理头：传递通道数和全局参数
            args.append([ch[x] for x in f])  # 添加通道数参数
            # 从全局配置获取FT参数
            if hasattr(d, 'get'):  # d is the config dict
                ft_coef = d.get('ft_coef', 4)
                lamda = d.get('lamda', 1.2) 
                d0 = d.get('d0', 2.2)
                ec = d.get('ec', 0.3)
                # 更新args为: [nc, ch, ft_coef, lamda, d0, inplace, ec]
                args = [args[0], args[1], ft_coef, lamda, d0, True, ec] 
        elif m is FourierInfer:
            # 为傅里叶头追加特征通道与默认stride（训练阶段不依赖stride，推理再更新）
            args.append([ch[x] for x in f])
        elif m is FourierFittingLayer:
            # 傅里叶级数拟合层：处理多输入，设置正确的输出通道数
            ch_list = [ch[x] for x in f] if isinstance(f, list) else [ch[f]]
            args.append(ch_list)  # 将输入通道列表作为 ch 参数传递
            # 输出通道数 = 2 + 4 * ft_coef，ft_coef 是第一个参数
            ft_coef = args[0]
            c2 = 2 + 4 * ft_coef  # 傅里叶系数长度
        elif m is FourierDetect:
            # 傅里叶检测头：类似标准检测头的处理
            args.append([ch[x] for x in f])
            c2 = args[1] if len(args) > 1 else 2 + 4 * 8  # ft_coef默认为8
        elif m is EdgeAwareDetect:
            # 边缘感知检测头：类似标准检测头的处理
            args.append([ch[x] for x in f])
        elif m is RTDETRDecoder:  # special case, channels arg must be passed in index 1
            args.insert(1, [ch[x] for x in f])
        elif m is CBLinear:
            c2 = args[0]
            c1 = ch[f]
            args = [c1, c2, *args[1:]]
        elif m is CBFuse:
            c2 = ch[f[-1]]
        else:
            c2 = ch[f]

        # 注意：不要覆写已有的 ch 历史，避免破坏后续 from 索引的通道映射
        # if m is OptimizedGSCNN_edge:
        #      ch[-1] = c2  # 不再强制覆写，保持默认的通道记录逻辑

        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module
        t = str(m)[8:-2].replace("__main__.", "")  # module type
        m.np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
        if verbose:
            LOGGER.info(f"{i:>3}{str(f):>20}{n_:>3}{m.np:10.0f}  {t:<45}{str(args):<30}")  # print
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load a YOLOv8 model from a YAML file."""
    import re

    path = Path(path)
    if path.stem in (f"yolov{d}{x}6" for x in "nsmlx" for d in (5, 8)):
        new_stem = re.sub(r"(\d+)([nslmx])6(.+)?$", r"\1\2-p6\3", path.stem)
        LOGGER.warning(f"WARNING ⚠️ Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}.")
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", str(path))  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = check_yaml(unified_path, hard=False) or check_yaml(path)
    d = yaml_load(yaml_file)  # model dict
    d["scale"] = guess_model_scale(path)
    d["yaml_file"] = str(path)
    return d


def guess_model_scale(model_path):
    """
    Takes a path to a YOLO model's YAML file as input and extracts the size character of the model's scale. The function
    uses regular expression matching to find the pattern of the model scale in the YAML file name, which is denoted by
    n, s, m, l, or x. The function returns the size character of the model scale as a string.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale, which can be n, s, m, l, or x.
    """
    with contextlib.suppress(AttributeError):
        import re

        return re.search(r"yolov\d+([nslmx])", Path(model_path).stem).group(1)  # n, s, m, l, or x
    return ""


def guess_model_task(model):
    """
    Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (nn.Module | dict): PyTorch model or model configuration in YAML format.

    Returns:
        (str): Task of the model ('detect', 'segment', 'classify', 'pose').

    Raises:
        SyntaxError: If the task of the model could not be determined.
    """

    def cfg2task(cfg):
        """Guess from YAML dictionary."""
        # 检查所有head层，支持多检测头架构
        head_modules = [layer[-2].lower() for layer in cfg["head"] if len(layer) >= 3]
        
        # 检查是否有检测相关模块
        detect_modules = {"detect", "ftinfer", "worlddetect", "v10detect"}
        if any(any(dm in m for dm in detect_modules) or m in detect_modules for m in head_modules):
            return "detect"
            
        # 检查其他任务类型
        for m in head_modules:
            if m in {"classify", "classifier", "cls", "fc"}:
                return "classify"
            if m == "segment":
                return "segment"
            if m == "pose":
                return "pose"
            if m == "obb":
                return "obb"
                
        # 回退到原始逻辑：只检查最后一层
        m = cfg["head"][-1][-2].lower()  # output module name
        if m in {"classify", "classifier", "cls", "fc"}:
            return "classify"
        if "detect" in m or m == "ftinfer":
            return "detect"
        if m == "segment":
            return "segment"
        if m == "pose":
            return "pose"
        if m == "obb":
            return "obb"

    # Guess from model cfg
    if isinstance(model, dict):
        with contextlib.suppress(Exception):
            return cfg2task(model)

    # Guess from PyTorch model
    if isinstance(model, nn.Module):  # PyTorch model
        for x in "model.args", "model.model.args", "model.model.model.args":
            with contextlib.suppress(Exception):
                return eval(x)["task"]
        for x in "model.yaml", "model.model.yaml", "model.model.model.yaml":
            with contextlib.suppress(Exception):
                return cfg2task(eval(x))

        for m in model.modules():
            if isinstance(m, Segment):
                return "segment"
            elif isinstance(m, Classify):
                return "classify"
            elif isinstance(m, Pose):
                return "pose"
            elif isinstance(m, OBB):
                return "obb"
            elif isinstance(m, (Detect, WorldDetect, v10Detect)):
                return "detect"

    # Guess from model filename
    if isinstance(model, (str, Path)):
        model = Path(model)
        if "-seg" in model.stem or "segment" in model.parts:
            return "segment"
        elif "-cls" in model.stem or "classify" in model.parts:
            return "classify"
        elif "-pose" in model.stem or "pose" in model.parts:
            return "pose"
        elif "-obb" in model.stem or "obb" in model.parts:
            return "obb"
        elif "detect" in model.parts:
            return "detect"

    # Unable to determine task from model
    LOGGER.warning(
        "WARNING ⚠️ Unable to automatically guess model task, assuming 'task=detect'. "
        "Explicitly define task for your model, i.e. 'task=detect', 'segment', 'classify','pose' or 'obb'."
    )
    return "detect"  # assume detect
# 将自定义模块注册到全局命名空间
globals()['OptimizedGSCNN_edge'] = OptimizedGSCNN_edge
globals()['FourierFittingLayer'] = FourierFittingLayer
globals()['FourierPostProcessor'] = FourierPostProcessor
globals()['FourierDetect'] = FourierDetect
globals()['EdgeAwareDetect'] = EdgeAwareDetect
globals()['FTInfer'] = FTInfer
globals()['EdgeGuidedFusion'] = EdgeGuidedFusion

