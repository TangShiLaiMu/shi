#!/usr/bin/env python3
"""
深度调试TaskAlignedAssigner - 找出为什么分配的实例这么少
"""
import torch
from ultralytics import YOLO

# 全局调试开关
debug_count = 0
max_debug = 5  # 只调试前5个batch

def patch_assigner():
    from ultralytics.utils import tal
    
    original_select_candidates_in_gts = tal.TaskAlignedAssigner.select_candidates_in_gts
    
    @staticmethod
    def debug_select_candidates_in_gts(xy_centers, gt_bboxes, eps=1e-9):
        """调试版select_candidates_in_gts"""
        global debug_count
        
        n_anchors = xy_centers.shape[0]
        bs, n_boxes, _ = gt_bboxes.shape
        
        # 调用原始函数
        lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
        bbox_deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2).view(bs, n_boxes, n_anchors, -1)
        
        # ⚠️ 检查当前使用的threshold
        result = bbox_deltas.amin(3).gt_(-32.0)  # 应该是-32.0
        
        if debug_count < max_debug:
            debug_count += 1
            print(f"\n[select_candidates_in_gts Debug #{debug_count}]")
            print(f"  Anchors: {n_anchors}")
            print(f"  GT boxes: {n_boxes} (batch {bs})")
            
            # 检查GT bbox格式
            valid_boxes = gt_bboxes[gt_bboxes.sum(-1) > 0]
            if len(valid_boxes) > 0:
                print(f"  GT bbox范围:")
                print(f"    x1: [{valid_boxes[:, 0].min():.3f}, {valid_boxes[:, 0].max():.3f}]")
                print(f"    y1: [{valid_boxes[:, 1].min():.3f}, {valid_boxes[:, 1].max():.3f}]")
                print(f"    x2: [{valid_boxes[:, 2].min():.3f}, {valid_boxes[:, 2].max():.3f}]")
                print(f"    y2: [{valid_boxes[:, 3].min():.3f}, {valid_boxes[:, 3].max():.3f}]")
                
                # 检查是否是xyxy格式
                widths = valid_boxes[:, 2] - valid_boxes[:, 0]
                heights = valid_boxes[:, 3] - valid_boxes[:, 1]
                print(f"  GT bbox尺寸:")
                print(f"    widths: [{widths.min():.3f}, {widths.max():.3f}]")
                print(f"    heights: [{heights.min():.3f}, {heights.max():.3f}]")
                
                if widths.max() > 10:
                    print(f"  ✓ xyxy格式（像素坐标）")
                elif widths.max() < 2:
                    print(f"  ✓ xyxy格式（归一化）")
                else:
                    print(f"  ⚠️  格式异常")
            
            # 检查anchor points范围
            print(f"  Anchor points范围:")
            print(f"    x: [{xy_centers[:, 0].min():.1f}, {xy_centers[:, 0].max():.1f}]")
            print(f"    y: [{xy_centers[:, 1].min():.1f}, {xy_centers[:, 1].max():.1f}]")
            
            # 检查bbox_deltas
            print(f"  Bbox deltas统计:")
            print(f"    min: {bbox_deltas.min():.3f}")
            print(f"    max: {bbox_deltas.max():.3f}")
            
            # 检查有多少anchor在bbox内（使用不同threshold）
            for threshold in [1e-9, -8.0, -16.0, -32.0, -64.0]:
                mask = bbox_deltas.amin(3).gt_(threshold)
                num_candidates = mask.sum().item()
                print(f"  threshold={threshold:8.1f}: {num_candidates:6d} candidates ({num_candidates/n_anchors/n_boxes*100:.2f}%)")
        
        return result
    
    tal.TaskAlignedAssigner.select_candidates_in_gts = debug_select_candidates_in_gts
    print("✅ TaskAlignedAssigner调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🐛 深度调试TaskAlignedAssigner")
    print("="*80)
    
    # 应用补丁
    patch_assigner()
    
    # 使用YOLOv8n（更简单，排除EdgeAware干扰）
    model = YOLO('yolov8n.yaml')
    model.model.yaml['nc'] = 8
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=2,  # 小batch便于调试
            imgsz=640,
            device=0,
            workers=0,
            name='assigner_debug',
            verbose=False,
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
    except KeyboardInterrupt:
        print("\n手动中断")
    
    print("\n" + "="*80)
    print("🐛 调试完成")
    print("="*80)
    print("关键检查点：")
    print("  1. GT bbox格式是否正确（应该是xyxy，像素坐标）")
    print("  2. Anchor points范围是否合理（0-640）")
    print("  3. 不同threshold下的候选数量")
    print("  4. 如果所有threshold的candidates都很少，说明GT bbox格式错误")
    print("="*80)


"""
深度调试TaskAlignedAssigner - 找出为什么分配的实例这么少
"""
import torch
from ultralytics import YOLO

# 全局调试开关
debug_count = 0
max_debug = 5  # 只调试前5个batch

def patch_assigner():
    from ultralytics.utils import tal
    
    original_select_candidates_in_gts = tal.TaskAlignedAssigner.select_candidates_in_gts
    
    @staticmethod
    def debug_select_candidates_in_gts(xy_centers, gt_bboxes, eps=1e-9):
        """调试版select_candidates_in_gts"""
        global debug_count
        
        n_anchors = xy_centers.shape[0]
        bs, n_boxes, _ = gt_bboxes.shape
        
        # 调用原始函数
        lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
        bbox_deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2).view(bs, n_boxes, n_anchors, -1)
        
        # ⚠️ 检查当前使用的threshold
        result = bbox_deltas.amin(3).gt_(-32.0)  # 应该是-32.0
        
        if debug_count < max_debug:
            debug_count += 1
            print(f"\n[select_candidates_in_gts Debug #{debug_count}]")
            print(f"  Anchors: {n_anchors}")
            print(f"  GT boxes: {n_boxes} (batch {bs})")
            
            # 检查GT bbox格式
            valid_boxes = gt_bboxes[gt_bboxes.sum(-1) > 0]
            if len(valid_boxes) > 0:
                print(f"  GT bbox范围:")
                print(f"    x1: [{valid_boxes[:, 0].min():.3f}, {valid_boxes[:, 0].max():.3f}]")
                print(f"    y1: [{valid_boxes[:, 1].min():.3f}, {valid_boxes[:, 1].max():.3f}]")
                print(f"    x2: [{valid_boxes[:, 2].min():.3f}, {valid_boxes[:, 2].max():.3f}]")
                print(f"    y2: [{valid_boxes[:, 3].min():.3f}, {valid_boxes[:, 3].max():.3f}]")
                
                # 检查是否是xyxy格式
                widths = valid_boxes[:, 2] - valid_boxes[:, 0]
                heights = valid_boxes[:, 3] - valid_boxes[:, 1]
                print(f"  GT bbox尺寸:")
                print(f"    widths: [{widths.min():.3f}, {widths.max():.3f}]")
                print(f"    heights: [{heights.min():.3f}, {heights.max():.3f}]")
                
                if widths.max() > 10:
                    print(f"  ✓ xyxy格式（像素坐标）")
                elif widths.max() < 2:
                    print(f"  ✓ xyxy格式（归一化）")
                else:
                    print(f"  ⚠️  格式异常")
            
            # 检查anchor points范围
            print(f"  Anchor points范围:")
            print(f"    x: [{xy_centers[:, 0].min():.1f}, {xy_centers[:, 0].max():.1f}]")
            print(f"    y: [{xy_centers[:, 1].min():.1f}, {xy_centers[:, 1].max():.1f}]")
            
            # 检查bbox_deltas
            print(f"  Bbox deltas统计:")
            print(f"    min: {bbox_deltas.min():.3f}")
            print(f"    max: {bbox_deltas.max():.3f}")
            
            # 检查有多少anchor在bbox内（使用不同threshold）
            for threshold in [1e-9, -8.0, -16.0, -32.0, -64.0]:
                mask = bbox_deltas.amin(3).gt_(threshold)
                num_candidates = mask.sum().item()
                print(f"  threshold={threshold:8.1f}: {num_candidates:6d} candidates ({num_candidates/n_anchors/n_boxes*100:.2f}%)")
        
        return result
    
    tal.TaskAlignedAssigner.select_candidates_in_gts = debug_select_candidates_in_gts
    print("✅ TaskAlignedAssigner调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🐛 深度调试TaskAlignedAssigner")
    print("="*80)
    
    # 应用补丁
    patch_assigner()
    
    # 使用YOLOv8n（更简单，排除EdgeAware干扰）
    model = YOLO('yolov8n.yaml')
    model.model.yaml['nc'] = 8
    
    try:
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=2,  # 小batch便于调试
            imgsz=640,
            device=0,
            workers=0,
            name='assigner_debug',
            verbose=False,
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
    except KeyboardInterrupt:
        print("\n手动中断")
    
    print("\n" + "="*80)
    print("🐛 调试完成")
    print("="*80)
    print("关键检查点：")
    print("  1. GT bbox格式是否正确（应该是xyxy，像素坐标）")
    print("  2. Anchor points范围是否合理（0-640）")
    print("  3. 不同threshold下的候选数量")
    print("  4. 如果所有threshold的candidates都很少，说明GT bbox格式错误")
    print("="*80)

