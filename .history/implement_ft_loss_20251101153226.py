#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
为YOLOv8-EdgeAware实现FTInfer损失（Anchor-free版本）

关键差异：
- YOLOv5-FT: 使用anchor索引 b,a,gj,gi
- YOLOv8: 使用fg_mask直接索引正样本

参考：
- YOLOv5-FT: yolov5-ft-polyiou_simple/utils/loss.py L382-406
- YOLOv8: ultralytics/utils/loss.py L231-321
"""

import torch
import torch.nn.functional as F

def add_ft_loss_to_v8():
    """
    修改ultralytics/utils/loss.py添加FTInfer损失计算
    """
    
    # 示例代码：如何在v8DetectionLoss中添加FT损失
    example_code = '''
class v8DetectionLoss:
    def __init__(self, model):
        # ... 现有代码 ...
        
        # ✅ 添加FT损失函数
        self.ft_coef = getattr(model.model[-1], 'ft_coef', 0)  # 从FTInfer头获取
        if self.ft_coef > 0:
            self.ft_length = 2 + 4 * self.ft_coef  # 18 = 2 + 4*4
            self.ftloss_xy = nn.SmoothL1Loss(reduction='mean')
            self.ftloss_coef = nn.SmoothL1Loss(reduction='mean')
            self.ft_lamda = 1.0  # FT损失权重
            print(f"✅ FT损失已启用：ft_coef={self.ft_coef}, ft_length={self.ft_length}")
    
    def __call__(self, preds, batch):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        # ✅ 分离Detect和FTInfer输出
        if isinstance(feats, list) and len(feats) == 6:
            detect_feats = feats[:3]  # [P3, P4, P5]
            ft_feats = feats[3:]      # [FT_P3, FT_P4, FT_P5]
        else:
            detect_feats = feats
            ft_feats = None
        
        # 标准Detect损失计算
        pred_scores, pred_distri = torch.cat([xi.view(detect_feats[0].shape[0], self.no, -1) 
                                              for xi in detect_feats], 2).split((self.nc, self.reg_max * 4), 1)
        # ... 现有的box_loss, cls_loss, dfl_loss计算 ...
        
        # ✅ FTInfer损失计算（关键部分）
        ft_loss_xy = torch.zeros(1, device=self.device)
        ft_loss_coef = torch.zeros(1, device=self.device)
        
        if ft_feats is not None and hasattr(self, 'ft_coef') and self.ft_coef > 0:
            # 检查batch是否有ft_coeffs标签
            if 'ft_coeffs' in batch:
                # 将FT特征展平为 [b, h*w, 18]
                ft_preds = []
                for ft_feat in ft_feats:
                    b, c, h, w = ft_feat.shape
                    ft_pred = ft_feat.view(b, c, -1).permute(0, 2, 1)  # [b, h*w, 18]
                    ft_preds.append(ft_pred)
                ft_preds_all = torch.cat(ft_preds, 1)  # [b, total_anchors, 18]
                
                # 使用fg_mask选择正样本
                # fg_mask来自TaskAlignedAssigner的输出，形状 [b, total_anchors]
                if fg_mask.sum() > 0:
                    # 正样本的FT预测
                    ft_pred_pos = ft_preds_all[fg_mask]  # [num_pos, 18]
                    
                    # 正样本的FT标签（需要从batch['ft_coeffs']构建）
                    # 这里需要根据target_gt_idx找到对应的GT FT系数
                    batch_idx = batch['batch_idx'].view(-1)
                    ft_gt_all = []
                    for i in range(batch_size):
                        img_ft = batch['ft_coeffs'][batch_idx == i]  # 该图像的所有GT FT
                        ft_gt_all.append(img_ft)
                    
                    # 根据target_gt_idx索引FT GT
                    ft_target_pos = ...  # [num_pos, 18]
                    
                    # 计算FT损失
                    ft_loss_xy = self.ftloss_xy(ft_pred_pos[:, :2], ft_target_pos[:, :2])
                    ft_loss_coef = self.ftloss_coef(ft_pred_pos[:, 2:], ft_target_pos[:, 2:])
        
        # 合并所有损失
        total_loss = (loss[0] * self.hyp.box + 
                      loss[1] * self.hyp.cls + 
                      loss[2] * self.hyp.dfl +
                      ft_loss_xy * self.ft_lamda * 0.1 +      # FT中心损失
                      ft_loss_coef * self.ft_lamda * 1.0)     # FT系数损失
        
        loss_items = torch.cat((loss.detach(), ft_loss_xy.detach(), ft_loss_coef.detach()))
        return total_loss, loss_items
    '''
    
    print("=" * 80)
    print("📝 FTInfer损失实现指南（Anchor-free版本）")
    print("=" * 80)
    
    print("\n🔑 关键差异：")
    print("  YOLOv5-FT (Anchor-based):")
    print("    - 输出：[b, na=3, H, W, 18]")
    print("    - 索引：b, a, gj, gi (包含anchor索引a)")
    print("    - 示例：pi_f = pF[b, a, gj, gi]")
    
    print("\n  YOLOv8 (Anchor-free):")
    print("    - 输出：[b, 18, H, W]")
    print("    - 索引：fg_mask [b, h*w] (boolean mask)")
    print("    - 示例：ft_pred_pos = ft_preds_all[fg_mask]")
    
    print("\n📊 实现步骤：")
    print("  1. ✅ FTInfer输出格式已正确（[b, 18, H, W]）")
    print("  2. ✅ 双检测头输出合并已完成")
    print("  3. ⚠️  需要修改v8DetectionLoss.__call__:")
    print("     - 分离detect_feats和ft_feats")
    print("     - 将ft_feats展平为[b, h*w, 18]")
    print("     - 使用fg_mask索引正样本")
    print("     - 计算SmoothL1Loss")
    print("  4. ⚠️  需要确保batch包含'ft_coeffs'")
    print("  5. ⚠️  需要建立target_gt_idx到ft_coeffs的映射")
    
    print("\n💡 为什么不能直接用YOLOv5-FT的代码？")
    print("  ❌ YOLOv5: indices[i] = (b, a, gj, gi, aab)")
    print("  ❌ YOLOv8: 没有anchor索引a！")
    print("  ✅ YOLOv8: 使用fg_mask布尔索引")
    
    print("\n🎯 当前建议：")
    print("  1. 先验证修复后的TaskAlignedAssigner效果")
    print("  2. 确保Detect头能正常训练（box_loss>0）")
    print("  3. 再实现FTInfer损失（这是增强功能，非必需）")
    
    print("\n" + "=" * 80)
    print("参考示例代码已生成（见上方）")
    print("=" * 80)

if __name__ == '__main__':
    add_ft_loss_to_v8()


# -*- coding: utf-8 -*-
"""
为YOLOv8-EdgeAware实现FTInfer损失（Anchor-free版本）

关键差异：
- YOLOv5-FT: 使用anchor索引 b,a,gj,gi
- YOLOv8: 使用fg_mask直接索引正样本

参考：
- YOLOv5-FT: yolov5-ft-polyiou_simple/utils/loss.py L382-406
- YOLOv8: ultralytics/utils/loss.py L231-321
"""

import torch
import torch.nn.functional as F

def add_ft_loss_to_v8():
    """
    修改ultralytics/utils/loss.py添加FTInfer损失计算
    """
    
    # 示例代码：如何在v8DetectionLoss中添加FT损失
    example_code = '''
class v8DetectionLoss:
    def __init__(self, model):
        # ... 现有代码 ...
        
        # ✅ 添加FT损失函数
        self.ft_coef = getattr(model.model[-1], 'ft_coef', 0)  # 从FTInfer头获取
        if self.ft_coef > 0:
            self.ft_length = 2 + 4 * self.ft_coef  # 18 = 2 + 4*4
            self.ftloss_xy = nn.SmoothL1Loss(reduction='mean')
            self.ftloss_coef = nn.SmoothL1Loss(reduction='mean')
            self.ft_lamda = 1.0  # FT损失权重
            print(f"✅ FT损失已启用：ft_coef={self.ft_coef}, ft_length={self.ft_length}")
    
    def __call__(self, preds, batch):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        # ✅ 分离Detect和FTInfer输出
        if isinstance(feats, list) and len(feats) == 6:
            detect_feats = feats[:3]  # [P3, P4, P5]
            ft_feats = feats[3:]      # [FT_P3, FT_P4, FT_P5]
        else:
            detect_feats = feats
            ft_feats = None
        
        # 标准Detect损失计算
        pred_scores, pred_distri = torch.cat([xi.view(detect_feats[0].shape[0], self.no, -1) 
                                              for xi in detect_feats], 2).split((self.nc, self.reg_max * 4), 1)
        # ... 现有的box_loss, cls_loss, dfl_loss计算 ...
        
        # ✅ FTInfer损失计算（关键部分）
        ft_loss_xy = torch.zeros(1, device=self.device)
        ft_loss_coef = torch.zeros(1, device=self.device)
        
        if ft_feats is not None and hasattr(self, 'ft_coef') and self.ft_coef > 0:
            # 检查batch是否有ft_coeffs标签
            if 'ft_coeffs' in batch:
                # 将FT特征展平为 [b, h*w, 18]
                ft_preds = []
                for ft_feat in ft_feats:
                    b, c, h, w = ft_feat.shape
                    ft_pred = ft_feat.view(b, c, -1).permute(0, 2, 1)  # [b, h*w, 18]
                    ft_preds.append(ft_pred)
                ft_preds_all = torch.cat(ft_preds, 1)  # [b, total_anchors, 18]
                
                # 使用fg_mask选择正样本
                # fg_mask来自TaskAlignedAssigner的输出，形状 [b, total_anchors]
                if fg_mask.sum() > 0:
                    # 正样本的FT预测
                    ft_pred_pos = ft_preds_all[fg_mask]  # [num_pos, 18]
                    
                    # 正样本的FT标签（需要从batch['ft_coeffs']构建）
                    # 这里需要根据target_gt_idx找到对应的GT FT系数
                    batch_idx = batch['batch_idx'].view(-1)
                    ft_gt_all = []
                    for i in range(batch_size):
                        img_ft = batch['ft_coeffs'][batch_idx == i]  # 该图像的所有GT FT
                        ft_gt_all.append(img_ft)
                    
                    # 根据target_gt_idx索引FT GT
                    ft_target_pos = ...  # [num_pos, 18]
                    
                    # 计算FT损失
                    ft_loss_xy = self.ftloss_xy(ft_pred_pos[:, :2], ft_target_pos[:, :2])
                    ft_loss_coef = self.ftloss_coef(ft_pred_pos[:, 2:], ft_target_pos[:, 2:])
        
        # 合并所有损失
        total_loss = (loss[0] * self.hyp.box + 
                      loss[1] * self.hyp.cls + 
                      loss[2] * self.hyp.dfl +
                      ft_loss_xy * self.ft_lamda * 0.1 +      # FT中心损失
                      ft_loss_coef * self.ft_lamda * 1.0)     # FT系数损失
        
        loss_items = torch.cat((loss.detach(), ft_loss_xy.detach(), ft_loss_coef.detach()))
        return total_loss, loss_items
    '''
    
    print("=" * 80)
    print("📝 FTInfer损失实现指南（Anchor-free版本）")
    print("=" * 80)
    
    print("\n🔑 关键差异：")
    print("  YOLOv5-FT (Anchor-based):")
    print("    - 输出：[b, na=3, H, W, 18]")
    print("    - 索引：b, a, gj, gi (包含anchor索引a)")
    print("    - 示例：pi_f = pF[b, a, gj, gi]")
    
    print("\n  YOLOv8 (Anchor-free):")
    print("    - 输出：[b, 18, H, W]")
    print("    - 索引：fg_mask [b, h*w] (boolean mask)")
    print("    - 示例：ft_pred_pos = ft_preds_all[fg_mask]")
    
    print("\n📊 实现步骤：")
    print("  1. ✅ FTInfer输出格式已正确（[b, 18, H, W]）")
    print("  2. ✅ 双检测头输出合并已完成")
    print("  3. ⚠️  需要修改v8DetectionLoss.__call__:")
    print("     - 分离detect_feats和ft_feats")
    print("     - 将ft_feats展平为[b, h*w, 18]")
    print("     - 使用fg_mask索引正样本")
    print("     - 计算SmoothL1Loss")
    print("  4. ⚠️  需要确保batch包含'ft_coeffs'")
    print("  5. ⚠️  需要建立target_gt_idx到ft_coeffs的映射")
    
    print("\n💡 为什么不能直接用YOLOv5-FT的代码？")
    print("  ❌ YOLOv5: indices[i] = (b, a, gj, gi, aab)")
    print("  ❌ YOLOv8: 没有anchor索引a！")
    print("  ✅ YOLOv8: 使用fg_mask布尔索引")
    
    print("\n🎯 当前建议：")
    print("  1. 先验证修复后的TaskAlignedAssigner效果")
    print("  2. 确保Detect头能正常训练（box_loss>0）")
    print("  3. 再实现FTInfer损失（这是增强功能，非必需）")
    
    print("\n" + "=" * 80)
    print("参考示例代码已生成（见上方）")
    print("=" * 80)

if __name__ == '__main__':
    add_ft_loss_to_v8()

