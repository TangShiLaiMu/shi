#!/usr/bin/env python3
"""
诊断EdgeAware的box_loss=0问题
在loss计算中注入调试代码
"""
import torch
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

# 全局计数器
debug_count = 0
max_debug = 3

def patch_v8detection_loss():
    """在v8DetectionLoss中注入调试代码"""
    original_call = loss_module.v8DetectionLoss.__call__
    
    def debug_call(self, preds, batch):
        global debug_count
        
        # 调用原始函数
        result = original_call(self, preds, batch)
        
        # 前3个batch打印调试信息
        if debug_count < max_debug:
            debug_count += 1
            loss, loss_items = result if isinstance(result, tuple) else (result, result)
            
            print(f"\n[Loss Debug #{debug_count}]")
            print(f"  box_loss: {loss_items[0].item():.6f}")
            print(f"  cls_loss: {loss_items[1].item():.6f}")
            print(f"  dfl_loss: {loss_items[2].item():.6f}")
            
            # 检查是否有fg_mask
            if hasattr(self, '_debug_fg_mask'):
                print(f"  fg_mask.sum(): {self._debug_fg_mask.sum().item()}")
                print(f"  target_scores.sum(): {self._debug_target_scores.sum().item()}")
        
        return result
    
    loss_module.v8DetectionLoss.__call__ = debug_call
    print("✅ v8DetectionLoss调试补丁已应用")

def patch_bbox_loss():
    """在BboxLoss中注入调试代码"""
    original_forward = loss_module.BboxLoss.forward
    
    def debug_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        # 保存fg_mask用于上层调试
        if hasattr(self, '__parent_loss'):
            self.__parent_loss._debug_fg_mask = fg_mask
            self.__parent_loss._debug_target_scores = target_scores
        
        global debug_count
        if debug_count <= max_debug and fg_mask.sum() == 0:
            print(f"\n[BboxLoss] ⚠️ fg_mask全为0！没有正样本用于box回归")
            print(f"  pred_bboxes shape: {pred_bboxes.shape}")
            print(f"  target_bboxes shape: {target_bboxes.shape}")
            print(f"  anchor_points shape: {anchor_points.shape}")
        
        return original_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask)
    
    loss_module.BboxLoss.forward = debug_forward
    print("✅ BboxLoss调试补丁已应用")

if __name__ == '__main__':
    print("="*80)
    print("🐛 诊断EdgeAware的box_loss=0问题")
    print("="*80)
    
    # 应用补丁
    patch_v8detection_loss()
    patch_bbox_loss()
    
    # 加载EdgeAware模型
    print("\n加载EdgeAware模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    # 链接bbox_loss到v8detection_loss
    # （这个hack允许我们在bbox_loss中访问v8detection_loss实例）
    from ultralytics.engine.trainer import BaseTrainer
    original_set_model_attributes = BaseTrainer.set_model_attributes
    
    def patched_set_model_attributes(self):
        result = original_set_model_attributes(self)
        if hasattr(self.model, 'criterion') and hasattr(self.model.criterion, 'bbox_loss'):
            self.model.criterion.bbox_loss.__parent_loss = self.model.criterion
        return result
    
    BaseTrainer.set_model_attributes = patched_set_model_attributes
    
    try:
        print("\n开始训练（1个epoch，将在前3个batch打印调试信息）...")
        print("-"*80)
        
        results = model.train(
            data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=2,
            name='diagnose_box_loss',
            verbose=False,
            exist_ok=True,
            
            # 禁用数据增强
            mosaic=0.0,
            scale=0.0,
            translate=0.0,
        )
        
        print("-"*80)
        print("\n✅ 训练完成")
        
    except KeyboardInterrupt:
        print("\n手动中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("📊 诊断结论：")
    print("  - 如果看到'fg_mask全为0'，说明TaskAlignedAssigner没有分配正样本")
    print("  - 如果box_loss始终=0但fg_mask>0，说明loss计算有问题")
    print("  - 对比EdgeAware和YOLOv8n的fg_mask数量")
    print("="*80)

