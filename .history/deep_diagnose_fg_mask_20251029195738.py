#!/usr/bin/env python3
"""
深度诊断：直接修改v8DetectionLoss.__call__方法
找出为什么有Instances但fg_mask.sum()=0
"""
import torch
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

debug_count = 0

def patch_v8detection_loss_deep():
    """深度注入调试代码到v8DetectionLoss.__call__"""
    original_call = loss_module.v8DetectionLoss.__call__
    
    def debug_call(self, preds, batch):
        global debug_count
        
        # 执行到assigner之前的所有代码
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        if isinstance(feats, list) and len(feats) == 6:
            feats = feats[:3]
        
        if not feats or len(feats) == 0:
            model_param = next(self.model.parameters())
            dummy_loss = model_param.new_zeros(1, requires_grad=True) + model_param.abs().mean() * 1e-8
            loss_items = torch.zeros(3, device=self.device)
            return dummy_loss, loss_items
        
        pred_scores, pred_distri = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.nc, self.reg_max * 4), 1
        )
        
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        from ultralytics.utils.tal import make_anchors
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        
        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        
        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        
        # ⚠️ 关键调试点：assigner调用
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        
        target_scores_sum = max(target_scores.sum(), 1)
        
        # 🔍 调试输出
        if debug_count < 3:
            debug_count += 1
            print(f"\n{'='*80}")
            print(f"[Deep Diagnosis #{debug_count}]")
            print(f"{'='*80}")
            print(f"📊 输入统计:")
            print(f"  batch_size: {batch_size}")
            print(f"  gt_labels shape: {gt_labels.shape}")
            print(f"  gt_bboxes shape: {gt_bboxes.shape}")
            print(f"  mask_gt.sum(): {mask_gt.sum().item()} (有效GT数量)")
            print(f"  pred_scores shape: {pred_scores.shape}")
            print(f"  pred_bboxes shape: {pred_bboxes.shape}")
            print(f"  anchor_points shape: {anchor_points.shape}")
            
            print(f"\n📊 Assigner输出:")
            print(f"  target_scores shape: {target_scores.shape}")
            print(f"  target_scores.sum(): {target_scores.sum().item()}")
            print(f"  target_bboxes shape: {target_bboxes.shape}")
            print(f"  fg_mask shape: {fg_mask.shape}")
            print(f"  fg_mask.sum(): {fg_mask.sum().item()} ⚠️ (前景样本数)")
            print(f"  fg_mask dtype: {fg_mask.dtype}")
            
            # 检查pred_bboxes的数值范围
            print(f"\n📊 pred_bboxes统计:")
            print(f"  min: {pred_bboxes.min().item():.3f}")
            print(f"  max: {pred_bboxes.max().item():.3f}")
            print(f"  mean: {pred_bboxes.mean().item():.3f}")
            print(f"  std: {pred_bboxes.std().item():.3f}")
            
            # 检查gt_bboxes
            valid_gt_mask = mask_gt.squeeze(-1).bool()  # 确保是布尔类型
            valid_gt = gt_bboxes[valid_gt_mask]
            if len(valid_gt) > 0:
                print(f"\n📊 gt_bboxes统计 (有效GT: {len(valid_gt)}):")
                print(f"  min: {valid_gt.min().item():.3f}")
                print(f"  max: {valid_gt.max().item():.3f}")
                print(f"  mean: {valid_gt.mean().item():.3f}")
            
            print(f"\n💡 分析:")
            if fg_mask.sum() == 0:
                print(f"  ⚠️  fg_mask全为0！TaskAlignedAssigner没有分配任何正样本")
                print(f"  → 可能原因：pred_bboxes质量太差，与GT无法匹配")
            elif fg_mask.sum() > 0:
                print(f"  ✅ fg_mask>0，有{fg_mask.sum().item()}个前景样本")
                print(f"  → 但为什么box_loss=0？继续检查BboxLoss...")
            print(f"{'='*80}\n")
        
        # Cls loss
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        
        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        
        return loss.sum() * batch_size, loss.detach()
    
    loss_module.v8DetectionLoss.__call__ = debug_call
    print("✅ v8DetectionLoss深度调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🔬 深度诊断：fg_mask为什么是0？")
    print("="*80)
    
    patch_v8detection_loss_deep()
    
    print("\n加载EdgeAware模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    try:
        print("\n开始训练（前3个batch将输出详细调试信息）...")
        print("-"*80)
        
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='deep_diagnose',
            verbose=False,
            exist_ok=True,
            
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print("-"*80)
        print("\n✅ 训练完成")
        
    except KeyboardInterrupt:
        print("\n⚠️  手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("📊 诊断总结")
    print("="*80)

