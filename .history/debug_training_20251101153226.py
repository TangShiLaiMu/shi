#!/usr/bin/env python3
"""
深度调试训练脚本 - 在loss计算时输出关键信息
"""
import torch
from ultralytics import YOLO

# 猴子补丁：在TaskAlignedAssigner中添加调试输出
def patch_task_aligned_assigner():
    from ultralytics.utils import tal
    
    original_forward = tal.TaskAlignedAssigner.forward
    
    @torch.no_grad()
    def debug_forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """带调试输出的forward"""
        # 调用原始forward
        result = original_forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = result
        
        # 统计信息
        batch_size = pd_scores.shape[0]
        num_anchors = pd_scores.shape[1]
        num_gts = mask_gt.sum().item()
        num_assigned = fg_mask.sum().item()
        
        if num_gts > 0:  # 只在有GT时打印
            print(f"\n[TaskAlignedAssigner Debug]")
            print(f"  Batch size: {batch_size}")
            print(f"  Total anchors: {num_anchors}")
            print(f"  GT objects: {num_gts}")
            print(f"  Assigned instances: {num_assigned}")
            print(f"  Assignment rate: {num_assigned/num_gts:.2f} instances/gt")
            
            # 检查GT bbox范围
            valid_gt_mask = mask_gt.squeeze(-1).bool()
            if valid_gt_mask.any():
                valid_gts = gt_bboxes[valid_gt_mask]
                print(f"  GT bbox范围:")
                print(f"    x: [{valid_gts[:, 0].min():.3f}, {valid_gts[:, 0].max():.3f}]")
                print(f"    y: [{valid_gts[:, 1].min():.3f}, {valid_gts[:, 1].max():.3f}]")
                print(f"    w: [{valid_gts[:, 2].min():.3f}, {valid_gts[:, 2].max():.3f}]")
                print(f"    h: [{valid_gts[:, 3].min():.3f}, {valid_gts[:, 3].max():.3f}]")
                
                # 检查是否归一化
                if valid_gts[:, [0, 1, 2, 3]].max() > 1.5:
                    print(f"  ⚠️  GT bbox未归一化！（值>1.5）")
            
            # 检查预测bbox范围
            print(f"  预测bbox范围:")
            print(f"    x: [{pd_bboxes[:, :, 0].min():.3f}, {pd_bboxes[:, :, 0].max():.3f}]")
            print(f"    y: [{pd_bboxes[:, :, 1].min():.3f}, {pd_bboxes[:, :, 1].max():.3f}]")
            print(f"    w: [{pd_bboxes[:, :, 2].min():.3f}, {pd_bboxes[:, :, 2].max():.3f}]")
            print(f"    h: [{pd_bboxes[:, :, 3].min():.3f}, {pd_bboxes[:, :, 3].max():.3f}]")
            
            # 检查anchor points范围
            print(f"  Anchor points范围:")
            print(f"    x: [{anc_points[:, 0].min():.1f}, {anc_points[:, 0].max():.1f}]")
            print(f"    y: [{anc_points[:, 1].min():.1f}, {anc_points[:, 1].max():.1f}]")
        
        return result
    
    tal.TaskAlignedAssigner.forward = debug_forward
    print("✅ TaskAlignedAssigner调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🐛 深度调试训练")
    print("="*80)
    print("将在每个batch显示TaskAlignedAssigner的详细信息")
    print("="*80)
    
    # 应用调试补丁
    patch_task_aligned_assigner()
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 只训练2个epoch，每个epoch打印详细信息
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=2,  # 只训练2个epoch用于调试
        batch=1,   # batch=1便于调试
        imgsz=640,
        device=0,
        workers=0,  # workers=0避免多进程干扰调试输出
        name='edgeaware_debug',
        verbose=True,
        
        # 禁用数据增强
        mosaic=0.0,
        scale=0.0,
        translate=0.0,
        fliplr=0.0,
    )
    
    print("\n" + "="*80)
    print("🐛 调试完成！请检查上述输出中的异常")
    print("="*80)


"""
深度调试训练脚本 - 在loss计算时输出关键信息
"""
import torch
from ultralytics import YOLO

# 猴子补丁：在TaskAlignedAssigner中添加调试输出
def patch_task_aligned_assigner():
    from ultralytics.utils import tal
    
    original_forward = tal.TaskAlignedAssigner.forward
    
    @torch.no_grad()
    def debug_forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """带调试输出的forward"""
        # 调用原始forward
        result = original_forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = result
        
        # 统计信息
        batch_size = pd_scores.shape[0]
        num_anchors = pd_scores.shape[1]
        num_gts = mask_gt.sum().item()
        num_assigned = fg_mask.sum().item()
        
        if num_gts > 0:  # 只在有GT时打印
            print(f"\n[TaskAlignedAssigner Debug]")
            print(f"  Batch size: {batch_size}")
            print(f"  Total anchors: {num_anchors}")
            print(f"  GT objects: {num_gts}")
            print(f"  Assigned instances: {num_assigned}")
            print(f"  Assignment rate: {num_assigned/num_gts:.2f} instances/gt")
            
            # 检查GT bbox范围
            valid_gt_mask = mask_gt.squeeze(-1).bool()
            if valid_gt_mask.any():
                valid_gts = gt_bboxes[valid_gt_mask]
                print(f"  GT bbox范围:")
                print(f"    x: [{valid_gts[:, 0].min():.3f}, {valid_gts[:, 0].max():.3f}]")
                print(f"    y: [{valid_gts[:, 1].min():.3f}, {valid_gts[:, 1].max():.3f}]")
                print(f"    w: [{valid_gts[:, 2].min():.3f}, {valid_gts[:, 2].max():.3f}]")
                print(f"    h: [{valid_gts[:, 3].min():.3f}, {valid_gts[:, 3].max():.3f}]")
                
                # 检查是否归一化
                if valid_gts[:, [0, 1, 2, 3]].max() > 1.5:
                    print(f"  ⚠️  GT bbox未归一化！（值>1.5）")
            
            # 检查预测bbox范围
            print(f"  预测bbox范围:")
            print(f"    x: [{pd_bboxes[:, :, 0].min():.3f}, {pd_bboxes[:, :, 0].max():.3f}]")
            print(f"    y: [{pd_bboxes[:, :, 1].min():.3f}, {pd_bboxes[:, :, 1].max():.3f}]")
            print(f"    w: [{pd_bboxes[:, :, 2].min():.3f}, {pd_bboxes[:, :, 2].max():.3f}]")
            print(f"    h: [{pd_bboxes[:, :, 3].min():.3f}, {pd_bboxes[:, :, 3].max():.3f}]")
            
            # 检查anchor points范围
            print(f"  Anchor points范围:")
            print(f"    x: [{anc_points[:, 0].min():.1f}, {anc_points[:, 0].max():.1f}]")
            print(f"    y: [{anc_points[:, 1].min():.1f}, {anc_points[:, 1].max():.1f}]")
        
        return result
    
    tal.TaskAlignedAssigner.forward = debug_forward
    print("✅ TaskAlignedAssigner调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🐛 深度调试训练")
    print("="*80)
    print("将在每个batch显示TaskAlignedAssigner的详细信息")
    print("="*80)
    
    # 应用调试补丁
    patch_task_aligned_assigner()
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 只训练2个epoch，每个epoch打印详细信息
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=2,  # 只训练2个epoch用于调试
        batch=1,   # batch=1便于调试
        imgsz=640,
        device=0,
        workers=0,  # workers=0避免多进程干扰调试输出
        name='edgeaware_debug',
        verbose=True,
        
        # 禁用数据增强
        mosaic=0.0,
        scale=0.0,
        translate=0.0,
        fliplr=0.0,
    )
    
    print("\n" + "="*80)
    print("🐛 调试完成！请检查上述输出中的异常")
    print("="*80)

