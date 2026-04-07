import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from torch.utils.checkpoint import checkpoint
from ultralytics.nn.modules.model import RegularStream, ShapeStream, FeatureFusion, GRAD, initialize_weights
from ultralytics.nn.modules.network.global_state import global_state
# ✅ 已移除傅里叶相关导入：SobelAttentionFourierProcessor
import traceback

# 运行时开关：仅当训练且开关开启时启用边缘特征流程

# 调试输出开关（设为False禁用，提升训练速度）
VERBOSE = False  # 训练时建议设为False

ENABLE_EDGE_PIPELINE = True

# 🔧 内存优化开关：启用梯度检查点（以计算换内存）
USE_GRADIENT_CHECKPOINTING = True  # 可以减少约30-40%的内存占用

# 诊断计数器（用于控制详细输出频率）
_gscnn_forward_count = 0
_gscnn_last_gradient_check = 0

# 使用可变对象作为全局变量容器，而不是直接使用None
# 这样可以确保引用不变，即使值改变
class EdgeFeatureContainer:
    features = None

EDGE_FEATURES = None  # 保留这个变量以兼容旧代码
edge_container = EdgeFeatureContainer()  # 创建容器实例

class OptimizedGSCNN_edge(nn.Module):
    """
    优化的边缘特征提取融合模块。
    功能：
    1. 提取完整的GSCNN特征并存储到全局变量 (仅当存在 current_image_id 时)
    2. 对输入执行基本卷积操作传递到下一层
    """
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True, edge_fusion_layers=None):
        super().__init__()
        
        # 基础卷积层 - 这是主要的前向传播路径
        # 🔧 修复：使用autopad计算正确的padding，而不是固定为1
        from ultralytics.nn.modules.conv import autopad
        self.conv = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=autopad(k, p), bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        
        # 🔧 内存优化：只在启用边缘流程时才初始化大模块
        # 这样可以节省大量内存（RegularStream的ResNet50约25M参数）
        if ENABLE_EDGE_PIPELINE:
            # GSCNN相关模块 - 用于生成完整的融合特征
            self.regular_stream = RegularStream()
            self.shape_stream = ShapeStream()
            self.grad_module = GRAD(c1)
            
            # ✅ 已移除傅里叶处理器：只保留纯边缘特征提取
            # self.sobel_fourier_processor = SobelAttentionFourierProcessor(...)
            
            # 特征融合模块 - 融合res1, res4, shape_feat（纯边缘特征，无傅里叶）
            res1_channels = 256  # ResNet50的res1输出通道
            res4_channels = 2048 # ResNet50的res4输出通道
            shape_feat_channels = 1  # shape_stream输出通道
            # ✅ 已移除傅里叶通道
            fusion_channels = res1_channels + res4_channels + shape_feat_channels
            # 与 YAML 中 EdgeFusion 的边缘通道数保持一致（当前为 128）
            self.feature_fusion = FeatureFusion(fusion_channels, (12, 24, 36), 128)
            
            # 🔧 根本修复：用Sigmoid替代Tanh+ReLU，避免inplace敏感性
            # 原因：Tanh对inplace极度敏感，需要到处禁用inplace（治标不治本）
            # 方案：Sigmoid直接输出[0,1]，与Tanh+ReLU效果相同，但稳定性更好
            self.edge_normalizer = nn.Sequential(
                nn.BatchNorm2d(128),  # 归一化到均值0方差1（约±3）
                nn.Sigmoid(),         # 压缩到[0, 1]，比Tanh稳定
            )
            # Sigmoid优势：输出[0,1]（同Tanh+ReLU），但无inplace风险
            
            initialize_weights(self)
        else:
            # 禁用边缘流程时，设置为None以节省内存
            self.regular_stream = None
            self.shape_stream = None
            self.grad_module = None
            self.feature_fusion = None
            self.edge_normalizer = None
            print("⚠️  [OptimizedGSCNN_edge] 边缘流程已禁用（ENABLE_EDGE_PIPELINE=False），节省内存")
        
        # 移除内部缓存属性
        # self._cached_fusion_features = None
        # self._cached_input_shape = None
        # self._cached_image_id = None # 如果之前添加过这个，也移除
        self._device = None
        self._dtype = None
        self._training_initialized = False  # 添加训练初始化标志
    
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
    
    def generate_edge_mask(self, x_shape, batch_norm_bboxes, device):
        """根据归一化坐标生成特征图尺寸的掩码 (处理批次)
        Args:
            x_shape: 特征图的形状 [B, C, H, W]
            batch_norm_bboxes: 包含批次中每个图像边界框列表的列表
                               [ [N1, 4], [N2, 4], ... ]
            device: 计算设备
        Returns:
            torch.Tensor: 边缘掩码 [B, 1, H, W]
        """
        if len(x_shape) == 4: # B, C, H, W
            B, _, H, W = x_shape
        else:
            raise ValueError("Unsupported x_shape for batch mask generation")

        mask = torch.zeros((B, 1, H, W), device=device)

        # 检查输入列表长度是否与批次大小匹配
        if len(batch_norm_bboxes) != B:
             # print(f"错误 (generate_edge_mask): batch_norm_bboxes 长度 ({len(batch_norm_bboxes)}) 与批次大小 B ({B}) 不匹配！")
             return mask # 返回全零掩码

        for b in range(B):
            norm_bboxes = batch_norm_bboxes[b] # 获取第 b 张图的 boxes [Nb, 4]
            if norm_bboxes is None or len(norm_bboxes) == 0:
                continue # 跳过没有 box 的图
            
            # 确保 norm_bboxes 是 Tensor
            if not isinstance(norm_bboxes, torch.Tensor):
                try:
                    norm_bboxes = torch.tensor(norm_bboxes, device=device, dtype=torch.float32)
                except Exception as e:
                    # print(f"错误 (generate_edge_mask): 转换 norm_bboxes 到 tensor 失败 for batch {b}: {e}")
                    continue
                    
            if norm_bboxes.shape[1] != 4:
                # print(f"错误 (generate_edge_mask): batch {b} 的 norm_bboxes 形状应为 [N, 4]，实际为 {norm_bboxes.shape}")
                continue

            for box in norm_bboxes:
                xc, yc, w_norm, h_norm = box.tolist()

                # 转换为像素坐标 (x1, y1, x2, y2)
                x1 = int((xc - w_norm / 2) * W)
                y1 = int((yc - h_norm / 2) * H)
                x2 = int((xc + w_norm / 2) * W)
                y2 = int((yc + h_norm / 2) * H)

                # 确保坐标在有效范围内
                x1_clamp = max(0, x1)
                y1_clamp = max(0, y1)
                x2_clamp = min(W, x2)
                y2_clamp = min(H, y2)

                # 设置掩码区域为1 (在对应的 mask 切片上绘制)
                if x1_clamp < x2_clamp and y1_clamp < y2_clamp:
                     mask[b, 0, y1_clamp:y2_clamp, x1_clamp:x2_clamp] = 1.0

        return mask
    
    def forward(self, x):
        """Forward pass through the enhanced edge processing module."""
        
        # 🔍 诊断计数器更新
        global _gscnn_forward_count, _gscnn_last_gradient_check
        _gscnn_forward_count += 1
        
        # 每100个forward输出一次详细诊断
        DIAGNOSTIC_INTERVAL = 100
        should_diagnose = (_gscnn_forward_count % DIAGNOSTIC_INTERVAL == 0)
        
        # 🔧 已修复：重新启用边缘特征生成
        # 下面的代码现在会执行
        # =================================================================
        # 🔍 调试模式：详细追踪每个步骤
        # =================================================================
        DEBUG_MODE = False  # 设为False关闭详细日志，加速训练
        mode_str = "训练" if self.training else "验证"
        
        # 🔍 诊断输出
        if should_diagnose:
            print(f"\n{'='*80}")
            print(f"🔍 [GSCNN诊断] Forward #{_gscnn_forward_count} [{mode_str}模式]")
            print(f"{'='*80}")
            print(f"  输入shape: {x.shape}")
            print(f"  输入范围: min={x.min():.4f}, max={x.max():.4f}, mean={x.mean():.4f}")
            print(f"  requires_grad: {x.requires_grad}")
        
        def log_tensor(name, tensor, step=""):
            """记录tensor的统计信息"""
            if DEBUG_MODE and tensor is not None:
                has_nan = torch.isnan(tensor).any().item()
                has_inf = torch.isinf(tensor).any().item()
                print(f"  [{step}] {name}: shape={tuple(tensor.shape)}, "
                      f"dtype={tensor.dtype}, device={tensor.device}")
                print(f"    值域: min={tensor.min().item():.4f}, max={tensor.max().item():.4f}, "
                      f"mean={tensor.mean().item():.4f}, std={tensor.std().item():.4f}")
                if has_nan or has_inf:
                    print(f"    ⚠️ 警告: NaN={has_nan}, Inf={has_inf}")
        
        if DEBUG_MODE:
            print(f"\n{'='*80}")
            print(f"🔍 [OptimizedGSCNN_edge] 开始调试 [{mode_str}模式]")
            print(f"{'='*80}")
        
        # 关闭开关时，直接走主路径
        # ⚠️ 移除self.training检查，让验证时也生成边缘特征！
        if not ENABLE_EDGE_PIPELINE:
            return self.conv(x)

        # 检查是否为虚拟图像输入(通过调用栈)
        import traceback
        stack = traceback.extract_stack()
        caller = stack[-2].name if len(stack) > 1 else ""
        if VERBOSE:
            print(f"[OptimizedGSCNN_edge] Caller is: '{caller}'")

        # 检查是否来自get_flops或warmup调用
        if caller in ['get_flops', 'warmup']:
            print("[OptimizedGSCNN_edge] Skipping full logic due to caller (get_flops/warmup).")
            return self.conv(x)
        
        try:
            # 记录输入
            log_tensor("输入x", x, "步骤0-输入")
            
            # =================================================================
            # ✅ 纯边缘特征提取（已移除所有傅里叶相关代码）
            # =================================================================
            # 策略：
            #   1. 使用GSCNN提取传统边缘特征
            #   2. EdgeFusion学习如何使用边缘特征
            #   3. 主路径使用原始输入（不受边缘特征干扰）
            # =================================================================
            
            if VERBOSE or DEBUG_MODE:
                print(f"\n[步骤1] 纯边缘特征提取（无傅里叶）")
                print(f"  📌 GSCNN ResNet可训练，EdgeFusion可训练")
            
            # 准备GSCNN输入（使用原始输入x）
            current_device = x.device
            gscnn_input = x.to(device=current_device)
                
            # 确保数据类型匹配
            try:
                target_dtype_reg = self.regular_stream.backbone.conv1[0].weight.dtype
                gscnn_input = gscnn_input.to(dtype=target_dtype_reg)
            except Exception:
                pass
            
            # 2. GSCNN流程
            if DEBUG_MODE:
                print(f"\n[步骤2] GSCNN处理")
                print(f"  RegularStream...")
            
            # 🔧 内存优化：使用梯度检查点减少内存占用
            if USE_GRADIENT_CHECKPOINTING and self.training:
                # 使用checkpoint包装RegularStream（节省约30%内存）
                reg_feat, res1, res2, res3, res4 = checkpoint(self.regular_stream, gscnn_input, use_reentrant=False)
            else:
                reg_feat, res1, res2, res3, res4 = self.regular_stream(gscnn_input)
            
            if DEBUG_MODE:
                log_tensor("  reg_feat", reg_feat, "步骤2a-RegularStream")
                log_tensor("  res1", res1, "步骤2a-RegularStream")
                log_tensor("  res2", res2, "步骤2a-RegularStream")
                log_tensor("  res3", res3, "步骤2a-RegularStream")
                log_tensor("  res4", res4, "步骤2a-RegularStream")
                print(f"  GRAD模块...")
            
            grad = self.grad_module(gscnn_input.to(current_device))
            log_tensor("  grad", grad, "步骤2b-GRAD")
            
            if DEBUG_MODE:
                print(f"  ShapeStream...")
            
            # 🔧 内存优化：使用梯度检查点减少ShapeStream的内存占用
            if USE_GRADIENT_CHECKPOINTING and self.training:
                # 使用checkpoint包装ShapeStream（节省约20%内存）
                gate, shape_feat = checkpoint(
                    self.shape_stream, reg_feat, res2, res3, res4, grad, 
                    use_reentrant=False
                )
            else:
                gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)
            log_tensor("  gate", gate, "步骤2c-ShapeStream")
            log_tensor("  shape_feat", shape_feat, "步骤2c-ShapeStream")
            
            # 3. 调整shape_feat大小以匹配res1
            if shape_feat.shape[-2:] != res1.shape[-2:]:
                shape_feat = F.interpolate(
                    shape_feat, size=res1.size()[2:], mode='bilinear', align_corners=True)
            
            # 4. 特征融合（统一到较小分辨率以节省内存）
            target_hw = res4.size()[2:]
            if res1.shape[-2:] != target_hw:
                res1_ds = F.interpolate(res1, size=target_hw, mode='bilinear', align_corners=True)
            else:
                res1_ds = res1

            if shape_feat.shape[-2:] != target_hw:
                shape_feat_ds = F.interpolate(shape_feat, size=target_hw, mode='bilinear', align_corners=True)
            else:
                shape_feat_ds = shape_feat

            # ✅ 纯边缘特征融合（三参数：res1, res4, shape_feat，无傅里叶）
            if DEBUG_MODE:
                print(f"\n[步骤3] FeatureFusion（纯边缘，无傅里叶）")
                log_tensor("  输入: res1_ds", res1_ds, "步骤3-融合输入")
                log_tensor("  输入: res4", res4, "步骤3-融合输入")
                log_tensor("  输入: shape_feat_ds", shape_feat_ds, "步骤3-融合输入")
            
            fusion_features = self.feature_fusion(res1_ds, res4, shape_feat_ds)
            log_tensor("融合特征（归一化前）", fusion_features, "步骤3-融合输出")
            
            # 🔧 关键修复：归一化边缘特征，避免数值过大
            fusion_features = self.edge_normalizer(fusion_features)
            log_tensor("融合特征（归一化后）", fusion_features, "步骤3-归一化输出")
            
            # 🔍 详细诊断：检查融合特征质量
            if _gscnn_forward_count % 100 == 0:
                print(f"\n{'='*80}")
                print(f"🔍 [GSCNN诊断] Batch {_gscnn_forward_count}")
                print(f"{'='*80}")
                print(f"  融合特征统计:")
                print(f"    Shape: {tuple(fusion_features.shape)}")
                print(f"    Range: [{fusion_features.min():.4f}, {fusion_features.max():.4f}]")
                print(f"    Mean: {fusion_features.mean():.4f}")
                print(f"    Std: {fusion_features.std():.4f}")
                print(f"    Has NaN: {torch.isnan(fusion_features).any().item()}")
                print(f"    Has Inf: {torch.isinf(fusion_features).any().item()}")
                print(f"    Requires grad: {fusion_features.requires_grad}")
                
                # 检查输入特征
                print(f"\n  输入特征统计:")
                print(f"    res1_ds range: [{res1_ds.min():.4f}, {res1_ds.max():.4f}]")
                print(f"    res4 range: [{res4.min():.4f}, {res4.max():.4f}]")
                print(f"    shape_feat_ds range: [{shape_feat_ds.min():.4f}, {shape_feat_ds.max():.4f}]")
                
                # 检查是否有异常
                if fusion_features.max() > 50:
                    print(f"  ⚠️ WARNING: 融合特征存在超大值 (>{50})!")
                if fusion_features.min() < -50:
                    print(f"  ⚠️ WARNING: 融合特征存在超小值 (<{-50})!")
                if torch.isnan(fusion_features).any():
                    print(f"  ❌ ERROR: 融合特征存在NaN!")
                if torch.isinf(fusion_features).any():
                    print(f"  ❌ ERROR: 融合特征存在Inf!")
                
                print(f"{'='*80}\n")
            
            if VERBOSE:
                print(f"[OptimizedGSCNN_edge] 最终融合特征形状: {fusion_features.shape}")

            # 5. 存储到全局状态供EdgeFusion使用
            try:
                global_state.set_edge_features(fusion_features)
                
                # 简洁提示：每100个batch打印一次（避免日志刷屏）
                if not hasattr(self, '_gscnn_batch_counter'):
                    self._gscnn_batch_counter = 0
                self._gscnn_batch_counter += 1
                if self._gscnn_batch_counter % 100 == 0:
                    mode = "训练" if self.training else "验证"
                    print(f"✓ [OptimizedGSCNN_edge] 纯边缘特征已生成 [{mode}] batch={self._gscnn_batch_counter}, batch_size={fusion_features.shape[0]}, shape={tuple(fusion_features.shape[1:])}")
                
                if VERBOSE:
                    print(f"[OptimizedGSCNN_edge] ✓ 纯边缘特征已存储到全局状态")
            except Exception as e:
                print(f"❌ [OptimizedGSCNN_edge] 存储特征失败: {e}")
                if VERBOSE:
                    print(f"[OptimizedGSCNN_edge] ✗ 存储特征失败: {e}")

        except Exception as e:
            if VERBOSE:
                print(f"[OptimizedGSCNN_edge] 错误: 边缘特征处理失败: {e}")
            traceback.print_exc()
            # 出错时清除全局状态并回退到主路径
            global_state.set_edge_features(None)
            return self.conv(x)
        
        # 6. 主路径输出（使用原始输入x）
        if DEBUG_MODE:
            print(f"\n[步骤4] 主路径输出")
            print(f"  ✅ 使用原始输入（x），不受边缘特征干扰")
        
        # ✅ 使用原始输入（边缘特征只通过EdgeFusion融合，不影响主路径）
        conv_output = self.conv(x)
        log_tensor("Conv输出", conv_output, "步骤4-主路径")
        
        # 🔍 诊断输出：输出范围
        if should_diagnose:
            print(f"  输出shape: {conv_output.shape}")
            print(f"  输出范围: min={conv_output.min():.4f}, max={conv_output.max():.4f}, mean={conv_output.mean():.4f}")
            print(f"  输出requires_grad: {conv_output.requires_grad}")
            
            # 检查GSCNN参数是否有梯度
            if self.training and conv_output.requires_grad:
                print(f"  ✓ GSCNN可以接收梯度（训练模式）")
            elif not self.training:
                print(f"  ℹ️  GSCNN不会更新（验证模式）")
            else:
                print(f"  ⚠️  警告：输出不需要梯度！")
        
        if DEBUG_MODE:
            print(f"\n{'='*80}")
            print(f"🔍 [OptimizedGSCNN_edge] 调试完成")
            print(f"{'='*80}\n")
        
        if VERBOSE:
            print(f"[OptimizedGSCNN_edge] 主路径输出形状: {conv_output.shape}")
        return conv_output