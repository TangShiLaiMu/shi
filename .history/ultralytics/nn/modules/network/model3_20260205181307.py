import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from ultralytics.nn.modules.model import RegularStream, ShapeStream, FeatureFusion, GRAD, initialize_weights
from ultralytics.nn.modules.network.global_state import global_state
from ultralytics.nn.modules.network.fourier_edge_generator import SobelAttentionFourierProcessor
import traceback

# 运行时开关：仅当训练且开关开启时启用边缘特征流程

# 调试输出开关（设为False禁用，提升训练速度）
VERBOSE = False  # 训练时建议设为False

ENABLE_EDGE_PIPELINE = True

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
        
        # GSCNN相关模块 - 用于生成完整的融合特征
        self.regular_stream = RegularStream()
        self.shape_stream = ShapeStream()
        self.grad_module = GRAD(c1)
        
        # Sobel边缘检测 + 注意力 + 傅里叶级数处理器
        # 使用ft_terms=5，使输出维度与FTInfer一致：2 + 4×(5-1) = 18维
        self.sobel_fourier_processor = SobelAttentionFourierProcessor(input_channels=c1, ft_terms=5, feature_dim=128)
        
        # 特征融合模块 - 融合res1, res4, shape_feat 以及可选的 fourier_feat
        res1_channels = 256  # ResNet50的res1输出通道
        res4_channels = 2048 # ResNet50的res4输出通道
        shape_feat_channels = 1  # shape_stream输出通道
        fourier_feat_channels = 128  # SobelAttentionFourierProcessor 输出通道
        fusion_channels = res1_channels + res4_channels + shape_feat_channels + fourier_feat_channels
        # 与 YAML 中 EdgeFusion 的边缘通道数保持一致（当前为 128）
        self.feature_fusion = FeatureFusion(fusion_channels, (12, 24, 36), 128)
        
        # 移除内部缓存属性
        # self._cached_fusion_features = None
        # self._cached_input_shape = None
        # self._cached_image_id = None # 如果之前添加过这个，也移除
        self._device = None
        self._dtype = None
        self._training_initialized = False  # 添加训练初始化标志
        
        initialize_weights(self)
    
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
            # 🔧 最优策略：GSCNN冻结 + EdgeFusion可训练 + enhanced_input进主路径
            # =================================================================
            # 原因：GSCNN太大，可训练会OOM（内存从500MB→5GB）
            # 策略：
            #   1. GSCNN用no_grad()冻结，提取边缘特征（省内存）
            #   2. EdgeFusion可训练，学习如何使用边缘特征（解决"噪声融合"）
            #   3. enhanced_input进主路径（关键！让边缘增强生效）
            # 效果：既解决性能问题，又不会OOM
            # =================================================================
            # --- 边缘特征处理流程：Sobel + 注意力 + 傅里叶级数拟合 ---
            if VERBOSE or DEBUG_MODE:
                print(f"\n[步骤1] 开始Sobel+注意力+傅里叶级数边缘特征处理")
                print(f"  📌 Sobel+Fourier可训练，GSCNN ResNet现在也可训练，EdgeFusion可训练")
                
            # 1. Sobel+Fourier处理器可训练（不大，不会OOM）
            fourier_feature_maps, fourier_coeffs_list = self.sobel_fourier_processor(x)
            
            log_tensor("傅里叶特征图", fourier_feature_maps, "步骤1-傅里叶")
            
            if VERBOSE:
                print(f"[OptimizedGSCNN_edge] 傅里叶增强特征图: {fourier_feature_maps.shape}")
            # 更清晰的日志：显示batch中样本数和每个样本的系数维度
            if len(fourier_coeffs_list) > 0:
                if VERBOSE:
                    print(f"[OptimizedGSCNN_edge] Batch样本数: {len(fourier_coeffs_list)}, 每个样本傅里叶系数维度: {fourier_coeffs_list[0].shape}")
                
            # 2. 混合原始特征和傅里叶增强特征（可训练，用于主路径）
            if DEBUG_MODE:
                print(f"\n[步骤2] 混合原始特征和傅里叶特征")
                print(f"  原始x通道: {x.shape[1]}, 傅里叶特征通道: {fourier_feature_maps.shape[1]}")
            
            # 🔧 修复：降低傅里叶权重从0.3到0.2，减少特征放大
            if fourier_feature_maps.shape[1] == x.shape[1]:
                # 通道数匹配，直接混合
                enhanced_input = 0.8 * x + 0.2 * fourier_feature_maps
                if DEBUG_MODE:
                    print(f"  通道匹配，直接混合: 0.8*x + 0.2*fourier")
            else:
                # 通道数不匹配，适配傅里叶特征
                if fourier_feature_maps.shape[1] > x.shape[1]:
                    # 傅里叶特征通道更多，平均池化降维
                    fourier_adapted = F.adaptive_avg_pool2d(fourier_feature_maps.mean(dim=1, keepdim=True), 
                                                          (fourier_feature_maps.shape[2], fourier_feature_maps.shape[3]))
                    fourier_adapted = fourier_adapted.expand(-1, x.shape[1], -1, -1)
                    if DEBUG_MODE:
                        print(f"  傅里叶通道较多，降维并扩展")
                else:
                    # 傅里叶特征通道较少，复制扩展
                    fourier_adapted = fourier_feature_maps.expand(-1, x.shape[1], -1, -1)
                    if DEBUG_MODE:
                        print(f"  傅里叶通道较少，扩展")
                
                # 🔧 修复：降低傅里叶权重从0.3到0.2，减少特征放大
                enhanced_input = 0.8 * x + 0.2 * fourier_adapted
            
            log_tensor("增强输入", enhanced_input, "步骤2-混合")
            
            if VERBOSE:
                print(f"[OptimizedGSCNN_edge] 增强输入形状: {enhanced_input.shape}")
                
            # 🔧 实验开关：统一控制整个傅里叶增强功能
            # False: 完全禁用傅里叶噪声（GSCNN和主路径都使用原始x）
            # True:  启用傅里叶增强（实验性，可能引入噪声）
            USE_FOURIER_ENHANCEMENT = False  # 🔴 设为True启用，False禁用
            
            # 🔧 关键修复：移除torch.no_grad()，让GSCNN可以学习边缘特征
            # 策略：降低batch size（16→8）来避免OOM，而不是冻结网络
            # with torch.no_grad():  # ← 已移除！让GSCNN学习
            
            # 3. 准备GSCNN输入（根据开关决定是否使用傅里叶增强）
            current_device = x.device
            
            if USE_FOURIER_ENHANCEMENT:
                # 使用傅里叶增强的输入
                gscnn_input = enhanced_input.to(device=current_device)
            else:
                # 使用原始输入（避免噪声污染）
                gscnn_input = x.to(device=current_device)
                
            # 确保数据类型匹配
            try:
                target_dtype_reg = self.regular_stream.backbone.conv1[0].weight.dtype
                gscnn_input = gscnn_input.to(dtype=target_dtype_reg)
            except Exception:
                pass
            
            # 4. GSCNN流程
            if DEBUG_MODE:
                print(f"\n[步骤3] GSCNN处理")
                print(f"  RegularStream...")
            
            reg_feat, res1, res2, res3, res4 = self.regular_stream(gscnn_input)
            
            if DEBUG_MODE:
                log_tensor("  reg_feat", reg_feat, "步骤3a-RegularStream")
                log_tensor("  res1", res1, "步骤3a-RegularStream")
                log_tensor("  res2", res2, "步骤3a-RegularStream")
                log_tensor("  res3", res3, "步骤3a-RegularStream")
                log_tensor("  res4", res4, "步骤3a-RegularStream")
                print(f"  GRAD模块...")
            
            grad = self.grad_module(gscnn_input.to(current_device))
            log_tensor("  grad", grad, "步骤3b-GRAD")
            
            if DEBUG_MODE:
                print(f"  ShapeStream...")
            
            gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)
            log_tensor("  gate", gate, "步骤3c-ShapeStream")
            log_tensor("  shape_feat", shape_feat, "步骤3c-ShapeStream")
            
            # 5. 调整shape_feat大小以匹配res1
            if shape_feat.shape[-2:] != res1.shape[-2:]:
                shape_feat = F.interpolate(
                    shape_feat, size=res1.size()[2:], mode='bilinear', align_corners=True)
            
            # 6. 特征融合（统一到较小分辨率以节省内存）
            target_hw = res4.size()[2:]
            if res1.shape[-2:] != target_hw:
                res1_ds = F.interpolate(res1, size=target_hw, mode='bilinear', align_corners=True)
            else:
                res1_ds = res1

            if shape_feat.shape[-2:] != target_hw:
                shape_feat_ds = F.interpolate(shape_feat, size=target_hw, mode='bilinear', align_corners=True)
            else:
                shape_feat_ds = shape_feat

            # 调整傅里叶特征图到目标尺寸
            if fourier_feature_maps.shape[-2:] != target_hw:
                fourier_resized = F.interpolate(fourier_feature_maps, size=target_hw, mode='bilinear', align_corners=True)
            else:
                fourier_resized = fourier_feature_maps
            
            # 通过四参接口进行融合：res1, res4, shape_feat, fourier
            if DEBUG_MODE:
                print(f"\n[步骤4] FeatureFusion")
                log_tensor("  输入: res1_ds", res1_ds, "步骤4-融合输入")
                log_tensor("  输入: res4", res4, "步骤4-融合输入")
                log_tensor("  输入: shape_feat_ds", shape_feat_ds, "步骤4-融合输入")
                log_tensor("  输入: fourier_resized", fourier_resized, "步骤4-融合输入")
            
            fusion_features = self.feature_fusion(res1_ds, res4, shape_feat_ds, fourier_resized)
            log_tensor("融合特征", fusion_features, "步骤4-融合输出")
            
            if VERBOSE:
                print(f"[OptimizedGSCNN_edge] 最终融合特征形状: {fusion_features.shape}")

            # 7. 存储到全局状态供EdgeFusion使用
            try:
                global_state.set_edge_features(fusion_features)
                
                # 简洁提示：显示batch和模式（每个batch打印一次）
                mode = "训练" if self.training else "验证"
                print(f"✓ [OptimizedGSCNN_edge] 边缘特征已生成 [{mode}] batch_size={fusion_features.shape[0]}, shape={tuple(fusion_features.shape[1:])}")
                
                if VERBOSE:
                    print(f"[OptimizedGSCNN_edge] ✓ 增强的边缘特征已存储到全局状态")
                
                # 同时存储傅里叶系数用于后续分析
                global_state.store_feature('fourier_coeffs', fourier_coeffs_list)
                if VERBOSE:
                    print(f"[OptimizedGSCNN_edge] ✓ 傅里叶系数已存储到全局状态")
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
        
        # 8. 主路径输出
        if DEBUG_MODE:
            print(f"\n[步骤5] 主路径输出")
            if USE_FOURIER_ENHANCEMENT:
                print(f"  ✅ 使用傅里叶增强的输入（enhanced_input）")
            else:
                print(f"  ✅ 使用原始输入（x），避免傅里叶噪声污染")
        
        # 🔧 根据之前设置的开关决定使用哪个输入
        if USE_FOURIER_ENHANCEMENT:
            # 使用傅里叶增强的输入
            conv_output = self.conv(enhanced_input)
        else:
            # 使用原始输入（不受傅里叶噪声污染）
            conv_output = self.conv(x)
        log_tensor("Conv输出", conv_output, "步骤5-主路径")
        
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