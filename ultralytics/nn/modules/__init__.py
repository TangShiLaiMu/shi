# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Ultralytics modules.

Example:
    Visualize a module with Netron.
    ```python
    from ultralytics.nn.modules import *
    import torch
    import os

    x = torch.ones(1, 128, 40, 40)
    m = Conv(128, 128)
    f = f"{m._get_name()}.onnx"
    torch.onnx.export(m, x, f)
    os.system(f"onnxslim {f} {f} && open {f}")  # pip install onnxslim
    ```
"""

from .block import (
    C1,
    C2,
    C3,
    C3TR,
    CIB,
    DFL,
    ELAN1,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    AConv,
    ADown,
    Attention,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C3Ghost,
    C3x,
    CBFuse,
    CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Proto,
    RepC3,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    SCDown,
    C2PSA,
    C2fPSA,
    C3k2,
)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    LightConv,
    RepConv,
    SpatialAttention,
    VoVGSCSP,
    VoVGSCSPC,
    GSConv,
    SPDConv,
    space_to_depth,
)
from .head import OBB, Classify, Detect, DetectWithFourier, FTDetect, Pose, RTDETRDecoder, Segment, WorldDetect, v10Detect
from .head_edgeaware_ft import EdgeAwareFTDetect
from .head_edgeaware_simplified import EdgeAwareDetect, EdgeAwareDetectV2
from .head_fourier_detect import FourierDetect
from .fourier_fitting import FourierFittingLayer, FourierPostProcessor
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)
from .CA import CoordAtt
from .model import (
    RegularStream,
    GatedSCNN,
    FeatureFusion,
    GatedConv,
    

)
from .network.model2 import OptimizedGSCNN
from .network.model3 import edge_container, OptimizedGSCNN_edge
from .network.edge_fusion import EdgeFusion
from .network.Filter import FTInfer
from .head_edgeaware import EdgeAwareDetect
from .head_fourier import FourierInfer, FourierLoss, FourierDetectionLoss
from .adaptive_fourier import AdaptiveFourierSelector, AdaptiveFourierProcessor, AdaptiveFourierLoss, AdaptiveFourierConfig
from .fourier_shape_classifier import ShapeAwareClassifier
from .occlusion_robust import OcclusionRobustLoss, ShapeCompletor
from .edge_fourier_fusion import EdgeGuidedFusion
__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "RepConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "TransformerLayer",
    "TransformerBlock",
    "MLPBlock",
    "LayerNorm2d",
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C2fAttn",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "Detect",
    "DetectWithFourier",
    "Segment",
    "Pose",
    "Classify",
    "TransformerEncoderLayer",
    "RepC3",
    "RTDETRDecoder",
    "AIFI",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "MSDeformAttn",
    "MLP",
    "ResNetLayer",
    "OBB",
    "WorldDetect",
    "v10Detect",
    "FTDetect",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "RepNCSPELAN4",
    "ADown",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "AConv",
    "ELAN1",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "SCDown",
    "SKAttention",
    "CoordAtt",
    "space_to_depth",
    "RegularStream",
    "GatedSCNN",
    "FeatureFusion",
    "GatedConv",
    "GSCNN",
    "OptimizedGSCNN",
    "EdgeFusion",
    "edge_container",
    "OptimizedGSCNN_edge",
    "EdgeAwareDetect",
    "EdgeAwareDetectV2", 
    "EdgeAwareFTDetect",
    "FourierDetect",
    "FourierFittingLayer",
    "FourierPostProcessor",
    "FourierInfer",
    "FourierLoss",
    "FourierDetectionLoss",
    "AdaptiveFourierSelector",
    "AdaptiveFourierProcessor", 
    "AdaptiveFourierLoss",
    "AdaptiveFourierConfig",
    "ShapeAwareClassifier",
    "OcclusionRobustLoss",
    "ShapeCompletor",
    "FTInfer",
    "EdgeGuidedFusion",
)
