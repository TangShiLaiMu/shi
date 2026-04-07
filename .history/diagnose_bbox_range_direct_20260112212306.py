#!/usr/bin/env python3
"""
最直接的诊断：在训练的第一个batch打印bboxes信息
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO

# Monkey patch训练循环，在第一个batch后退出并打印信息
original_train = None
first_batch_data = {}

def patched_do_train(self, world_size=1):
    """Hook到训练循环"""
    # 准备数据
    self.epoch = 0
    self.best_fitness = 0.0
    
    # 获取dataloader
    self.train_loader = self.get_dataloader(self.trainset, batch_size=self.batch_size, rank=-1, mode='train')
    
    # 获取第一个batch
    print("\n" + "="*80)
    print("🔍 获取第一个训练batch...")
    print("="*80)
    
    batch = next(iter(self.train_loader))
    
    # 分析batch
    print("\n📊 Batch内容:")
    for key in batch.keys():
        if isinstance(batch[key], torch.Tensor):
            print(f"  {key}: shape={batch[key].shape}, dtype={batch[key].dtype}")
        else:
            print(f"  {key}: type={type(batch[key])}")
    
    # 重点分析bboxes
    if 'bboxes' in batch:
        bboxes = batch['bboxes']
        print("\n" + "="*80)
        print("📏 BBoxes 数值分析")
        print("="*80)
        print(f"  Shape: {bboxes.shape}")
        print(f"  总bbox数: {len(bboxes)}")
        print()
        print(f"  最小值: {bboxes.min():.6f}")
        print(f"  最大值: {bboxes.max():.6f}")
        print(f"  平均值: {bboxes.mean():.6f}")
        print(f"  标准差: {bboxes.std():.6f}")
        
        # 各列统计
        print()
        print("  各坐标轴统计:")
        coord_names = ['x1', 'y1', 'x2', 'y2']
        for i in range(min(4, bboxes.shape[1])):
            col = bboxes[:, i]
            print(f"    {coord_names[i]}: min={col.min():.4f}, max={col.max():.4f}, mean={col.mean():.4f}")
        
        # 样本展示
        print()
        print("  前10个bbox样本:")
        for i in range(min(10, len(bboxes))):
            bbox = bboxes[i]
            if bbox.shape[0] >= 4:
                print(f"    [{i:2d}] [{bbox[0]:7.4f}, {bbox[1]:7.4f}, {bbox[2]:7.4f}, {bbox[3]:7.4f}]")
        
        # 判断
        max_val = bboxes.max().item()
        print()
        print("="*80)
        print("🎯 判断结果")
        print("="*80)
        
        if max_val <= 1.0:
            print("""
✅ BBoxes是 **归一化坐标** (0-1)

结论：
  - BBox像素转换修复是 **正确的**
  - 需要转换: bbox * 640 才能与傅里叶系数匹配
  - 性能下降的原因在别处（可能是梯度冲突）

下一步：
  1. 检查 use_gradient_stop 的影响
  2. 对比 gradient_stop=True vs False
""")
        elif max_val > 10.0:
            print(f"""
❌ BBoxes是 **像素坐标** (max={max_val:.1f})

🚨 **找到BUG了！**

当前代码（end_to_end_fourier_loss_improved.py 514-519行）错误地进行了转换：
  gt_bboxes_pixel[:, [0, 2]] *= 640  # ❌ 错误！bbox已经是像素坐标
  
这导致：
  - bbox坐标放大640倍 ({max_val:.0f} * 640 = {max_val*640:.0f})
  - 傅里叶系数缩放因子错误640倍
  - 训练完全崩溃
  - 性能从0.612降到0.460 (-25%)

🔧 修复方案：
  1. 注释掉 ultralytics/utils/end_to_end_fourier_loss_improved.py 第514-519行
  2. 重新训练
  3. 预期性能恢复到~0.60

修复代码位置:
  # 🔧 注释掉这段代码：
  # img_h, img_w = batch['img'].shape[2:]
  # gt_bboxes_pixel = gt_bboxes.clone()
  # gt_bboxes_pixel[:, [0, 2]] *= img_w
  # gt_bboxes_pixel[:, [1, 3]] *= img_h
  # gt_bboxes = gt_bboxes_pixel
""")
        else:
            print(f"""
⚠️  不确定 (max={max_val:.4f})

需要进一步检查数据格式。
""")
    else:
        print("\n❌ Batch中没有'bboxes'键！")
    
    # 检查图像
    if 'img' in batch:
        img = batch['img']
        print()
        print("🖼️  图像信息:")
        print(f"  shape: {img.shape} [batch, channels, height, width]")
    
    print()
    print("="*80)
    print("✅ 诊断完成，退出训练")
    print("="*80)
    
    # 不继续训练，直接退出
    raise KeyboardInterrupt("诊断完成")

# Monkey patch
from ultralytics.engine import trainer
original_do_train = trainer.BaseTrainer._do_train
trainer.BaseTrainer._do_train = patched_do_train

print("="*80)
print("🔍 BBox诊断工具 - 直接模式")
print("="*80)
print("策略: Hook训练循环，在第一个batch后退出")
print("="*80)
print()

# 创建模型并启动"训练"
model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')

try:
    model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=1,
        batch=8,
        imgsz=640,
        device=0,
        verbose=False,
    )
except KeyboardInterrupt:
    print("\n✓ 诊断正常完成")
except Exception as e:
    print(f"\n⚠️  异常: {e}")
    import traceback
    traceback.print_exc()

print()

