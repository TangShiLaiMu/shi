# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import matplotlib.pyplot as plt
# import numpy as np
# import os
# from ultralytics.nn.modules.model import RegularStream, ShapeStream, FeatureFusion, GRAD, initialize_weights
# from ultralytics.nn.modules.network.global_state import global_state
# import traceback

# # 使用可变对象作为全局变量容器，而不是直接使用None
# # 这样可以确保引用不变，即使值改变
# class EdgeFeatureContainer:
#     features = None

# EDGE_FEATURES = None  # 保留这个变量以兼容旧代码
# edge_container = EdgeFeatureContainer()  # 创建容器实例

# class OptimizedGSCNN_edge(nn.Module):
#     """
#     优化的边缘特征提取融合模块。
#     功能：
#     1. 提取完整的GSCNN特征并存储到全局变量 (仅当存在 current_image_id 时)
#     2. 对输入执行基本卷积操作传递到下一层
#     """
#     def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True, edge_fusion_layers=None):
#         super().__init__()
        
#         # 基础卷积层 - 这是主要的前向传播路径
#         self.conv = nn.Sequential(
#             nn.Conv2d(c1, c2, kernel_size=3, stride=s, padding=1, bias=False),
#             nn.BatchNorm2d(c2),
#             nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
#         )
        
#         # GSCNN相关模块 - 用于生成完整的融合特征
#         self.regular_stream = RegularStream()
#         self.shape_stream = ShapeStream()
#         self.grad_module = GRAD(c1)
        
#         # 特征融合模块 - 融合res1, res4和shape_feat
#         res1_channels = 256  # ResNet50的res1输出通道
#         res4_channels = 2048 # ResNet50的res4输出通道
#         shape_feat_channels = 1  # shape_stream输出通道
#         fusion_channels = res1_channels + res4_channels + shape_feat_channels
#         self.feature_fusion = FeatureFusion(fusion_channels, (12, 24, 36), 64)  # 输出通道设为64
        
#         # 移除内部缓存属性
#         # self._cached_fusion_features = None
#         # self._cached_input_shape = None
#         # self._cached_image_id = None # 如果之前添加过这个，也移除
#         self._device = None
#         self._dtype = None
        
#         initialize_weights(self)
    
#     def _set_bn_types(self, module, dtype):
#         """递归设置所有BatchNorm层的参数类型"""
#         for child in module.modules():
#             if isinstance(child, nn.BatchNorm2d):
#                 if hasattr(child, 'running_mean') and child.running_mean is not None:
#                     child.running_mean = child.running_mean.to(dtype)
#                 if hasattr(child, 'running_var') and child.running_var is not None:
#                     child.running_var = child.running_var.to(dtype)
#                 if hasattr(child, 'weight') and child.weight is not None:
#                     child.weight.data = child.weight.data.to(dtype)
#                 if hasattr(child, 'bias') and child.bias is not None:
#                     child.bias.data = child.bias.data.to(dtype)
    
#     def generate_edge_mask(self, x_shape, batch_norm_bboxes, device):
#         """根据归一化坐标生成特征图尺寸的掩码 (处理批次)
#         Args:
#             x_shape: 特征图的形状 [B, C, H, W]
#             batch_norm_bboxes: 包含批次中每个图像边界框列表的列表
#                                [ [N1, 4], [N2, 4], ... ]
#             device: 计算设备
#         Returns:
#             torch.Tensor: 边缘掩码 [B, 1, H, W]
#         """
#         if len(x_shape) == 4: # B, C, H, W
#             B, _, H, W = x_shape
#         else:
#             raise ValueError("Unsupported x_shape for batch mask generation")

#         mask = torch.zeros((B, 1, H, W), device=device)

#         # 检查输入列表长度是否与批次大小匹配
#         if len(batch_norm_bboxes) != B:
#              # print(f"错误 (generate_edge_mask): batch_norm_bboxes 长度 ({len(batch_norm_bboxes)}) 与批次大小 B ({B}) 不匹配！")
#              return mask # 返回全零掩码

#         for b in range(B):
#             norm_bboxes = batch_norm_bboxes[b] # 获取第 b 张图的 boxes [Nb, 4]
#             if norm_bboxes is None or len(norm_bboxes) == 0:
#                 continue # 跳过没有 box 的图
            
#             # 确保 norm_bboxes 是 Tensor
#             if not isinstance(norm_bboxes, torch.Tensor):
#                 try:
#                     norm_bboxes = torch.tensor(norm_bboxes, device=device, dtype=torch.float32)
#                 except Exception as e:
#                     # print(f"错误 (generate_edge_mask): 转换 norm_bboxes 到 tensor 失败 for batch {b}: {e}")
#                     continue
                    
#             if norm_bboxes.shape[1] != 4:
#                 # print(f"错误 (generate_edge_mask): batch {b} 的 norm_bboxes 形状应为 [N, 4]，实际为 {norm_bboxes.shape}")
#                 continue

#             for box in norm_bboxes:
#                 xc, yc, w_norm, h_norm = box.tolist()

#                 # 转换为像素坐标 (x1, y1, x2, y2)
#                 x1 = int((xc - w_norm / 2) * W)
#                 y1 = int((yc - h_norm / 2) * H)
#                 x2 = int((xc + w_norm / 2) * W)
#                 y2 = int((yc + h_norm / 2) * H)

#                 # 确保坐标在有效范围内
#                 x1_clamp = max(0, x1)
#                 y1_clamp = max(0, y1)
#                 x2_clamp = min(W, x2)
#                 y2_clamp = min(H, y2)

#                 # 设置掩码区域为1 (在对应的 mask 切片上绘制)
#                 if x1_clamp < x2_clamp and y1_clamp < y2_clamp:
#                      mask[b, 0, y1_clamp:y2_clamp, x1_clamp:x2_clamp] = 1.0

#         return mask
    
#     def forward(self, x):
#         """Forward pass through the GSCNN module."""
#         print(f"\n--- [OptimizedGSCNN_edge FORWARD CALLED] --- Batch size: {x.shape[0]}\n")

#         # 检查是否为虚拟图像输入(通过调用栈)
#         import traceback
#         stack = traceback.extract_stack()
#         caller = stack[-2].name if len(stack) > 1 else ""
#         print(f"[OptimizedGSCNN_edge] Caller is: '{caller}'")

#         # 检查是否来自get_flops或warmup调用
#         if caller in ['get_flops', 'warmup']:
#             print("[OptimizedGSCNN_edge] Skipping full logic due to caller (get_flops/warmup).")
#             return self.conv(x) # 在GSCNN之前，应该返回主路径的卷积结果
        
#         current_batch_size = x.shape[0]
        
#         try:
#             # --- 简化后的边界框获取逻辑 ---
#             # 直接从 global_state 获取由 collate_fn 准备好的 bboxes
#             bbox_key = 'current_batch_norm_bboxes'
#             bboxes_to_use = global_state.get_feature(bbox_key)
#             print(f"[OptimizedGSCNN_edge] Retrieved '{bbox_key}' from state. Found: {bboxes_to_use is not None}")
                
#             if bboxes_to_use is None:
#                 print(f"[OptimizedGSCNN_edge] Warning: No bboxes found for key '{bbox_key}' in state.")
#                 # print(f"[OptimizedGSCNN] Available keys in state: {list(global_state._feature_store.keys())}")
#                 global_state.set_edge_features(None)
#                 return self.conv(x) # 返回主路径卷积结果

#             # 检查格式是否为列表，且长度与批次大小一致
#             if not (isinstance(bboxes_to_use, list) and len(bboxes_to_use) == current_batch_size):
#                  # print(f"[OptimizedGSCNN] 警告: bbox 列表格式或长度不匹配. Got len {len(bboxes_to_use)}, expected {current_batch_size}")
#                  global_state.set_edge_features(None)
#                  return self.conv(x)

#             # 检查列表内元素是否有效
#             has_valid_bboxes = False
#             for i, bbox_tensor in enumerate(bboxes_to_use):
#                 if bbox_tensor is None:
#                     # 将 None 替换为空张量以保持一致性
#                     bboxes_to_use[i] = torch.zeros((0, 4), device=x.device, dtype=x.dtype)
#                 elif isinstance(bbox_tensor, torch.Tensor) and bbox_tensor.numel() > 0:
#                     has_valid_bboxes = True
            
#             # 如果整个批次都没有任何有效的边界框，则跳过GSCNN
#             if not has_valid_bboxes:
#                 # print("[OptimizedGSCNN] No valid bboxes found for GSCNN processing. Clearing edge features.")
#                 global_state.set_edge_features(None)
#                 return self.conv(x) # 返回主路径卷积结果

#             # --- 后续处理逻辑 (使用 bboxes_to_use) ---
#             try:
#                 # print("[OptimizedGSCNN] Processing with bboxes...")
#                 with torch.no_grad(): # GSCNN 计算通常不需要梯度
#                     # 1. 创建掩码
#                     masked_input = x.clone()
#                     try:
#                         bbox_mask = self.generate_edge_mask(x.shape, bboxes_to_use, x.device)
#                         masked_input = masked_input * bbox_mask
#                     except Exception as e:
#                         print(f"[OptimizedGSCNN] 错误: 应用边界框掩码出错: {e}")
#                         traceback.print_exc()
#                         masked_input = x # 出错时回退

#                     # 确保输入在正确设备和类型上
#                     current_device = x.device
#                     masked_input_on_device = masked_input.to(device=current_device)
#                     try:
#                         target_dtype_reg = self.regular_stream.backbone.conv1[0].weight.dtype
#                         masked_input_on_device = masked_input_on_device.to(dtype=target_dtype_reg)
#                     except Exception:
#                         pass
                    
#                     # 2. GSCNN流程
#                     reg_feat, res1, res2, res3, res4 = self.regular_stream(masked_input_on_device)
#                     grad = self.grad_module(masked_input_on_device.to(current_device))
#                     gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)

#                     # 2.4 调整大小
#                     if shape_feat.shape[-2:] != res1.shape[-2:]:
#                         shape_feat = F.interpolate(
#                             shape_feat, size=res1.size()[2:], mode='bilinear', align_corners=True)

#                     # 2.5 特征融合
#                     fusion_features = self.feature_fusion(res1, res4, shape_feat)

#                     # 3. 保存到全局状态
#                     if 'fusion_features' in locals() and fusion_features is not None:
#                         # print(f"[OptimizedGSCNN] Setting edge features to global state. Shape: {fusion_features.shape}")
#                         global_state.set_edge_features(fusion_features)
#                     else:
#                         global_state.set_edge_features(None)

#             except Exception as e:
#                  print(f"[OptimizedGSCNN] 错误: GSCNN 计算或特征存储出错: {e}")
#                  traceback.print_exc()
#                  global_state.set_edge_features(None)

#         except Exception as e:
#             print(f"[OptimizedGSCNN] 错误: OptimizedGSCNN Forward 顶层异常: {str(e)}")
#             traceback.print_exc()
#             global_state.set_edge_features(None) # 发生任何错误时都清除边缘特征

#         # --- 主要前向传播路径 (始终执行) ---
#         return self.conv(x)