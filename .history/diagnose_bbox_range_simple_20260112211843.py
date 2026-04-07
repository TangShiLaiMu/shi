#!/usr/bin/env python3
"""
快速诊断：检查batch['bboxes']是归一化坐标还是像素坐标
简化版 - 直接使用YOLO trainer的dataloader
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO

print("="*80)
print("🔍 诊断：batch['bboxes']的数值范围")
print("="*80)
print()

# 创建模型并初始化trainer
print("创建模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')

print("初始化trainer...")
# 使用train的参数但不真正训练
model.trainer = model._smart_load('train')(
    overrides={
        'data': '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        'epochs': 1,
        'batch': 8,
        'imgsz': 640,
        'device': 0,
        'verbose': False,
    },
    _callbacks=model.callbacks
)

# 准备数据
print("准备数据...")
model.trainer.data = model.trainer.check_dataset(model.trainer.data)
model.trainer.get_model()
model.trainer.model = model.trainer.model.to(model.trainer.device)

# 构建dataloader
print("构建dataloader...")
model.trainer.train_loader = model.trainer.get_dataloader(
    model.trainer.trainset, 
    batch_size=8,
    rank=-1,
    mode='train'
)

print("获取第一个batch...")
batch = next(iter(model.trainer.train_loader))

# 将batch移到CPU方便查看
if isinstance(batch, dict):
    batch = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

print()
print("="*80)
print("📊 Batch数据分析")
print("="*80)

# 检查bboxes
if 'bboxes' in batch:
    bboxes = batch['bboxes']
    print(f"\n✓ 找到 bboxes")
    print(f"  shape: {bboxes.shape}")
    print(f"  dtype: {bboxes.dtype}")
    print()
    print(f"📏 数值范围:")
    print(f"  min:  {bboxes.min():.6f}")
    print(f"  max:  {bboxes.max():.6f}")
    print(f"  mean: {bboxes.mean():.6f}")
    print(f"  std:  {bboxes.std():.6f}")
    print()
    
    # 分析各列
    print("📊 各坐标范围:")
    coord_names = ['x1', 'y1', 'x2', 'y2']
    for i, name in enumerate(coord_names):
        if i < bboxes.shape[1]:
            col = bboxes[:, i]
            print(f"  {name}: [{col.min():.4f}, {col.max():.4f}]")
    print()
    
    # 判断类型
    max_val = bboxes.max().item()
    
    if max_val <= 1.0:
        verdict = "✅ **归一化坐标** (0-1)"
        is_correct = "正确"
        color = "绿色"
    elif max_val > 10.0:
        verdict = "❌ **像素坐标** (0-640)"
        is_correct = "错误"
        color = "红色"
    else:
        verdict = "⚠️  **不确定** (1-10之间)"
        is_correct = "需进一步确认"
        color = "黄色"
    
    print("="*80)
    print(f"🎯 判断结果: {verdict}")
    print("="*80)
    
    # 显示几个样本
    print()
    print("📦 前10个bbox样本:")
    for i in range(min(10, len(bboxes))):
        bbox = bboxes[i]
        print(f"  [{i}] x1={bbox[0]:.4f}, y1={bbox[1]:.4f}, x2={bbox[2]:.4f}, y2={bbox[3]:.4f}")
    
    print()
    print("="*80)
    print("💡 结论")
    print("="*80)
    
    if max_val <= 1.0:
        print("""
✅ BBox像素转换修复是**正确的**！

bboxes是归一化坐标 (0-1)，需要转换为像素坐标才能与傅里叶系数匹配。

当前修复代码（ultralytics/utils/end_to_end_fourier_loss_improved.py 514-519行）:
  img_h, img_w = batch['img'].shape[2:]
  gt_bboxes_pixel[:, [0, 2]] *= img_w  # ✅ 正确
  gt_bboxes_pixel[:, [1, 3]] *= img_h  # ✅ 正确

性能下降的原因可能是：
  1. ⭐⭐⭐ use_gradient_stop=False 导致梯度冲突（最可能）
  2. ⭐⭐ 傅里叶权重设置不当 (ft_xy_weight/ft_coef_weight)
  3. ⭐ 其他超参数问题
  
下一步：
  1. 检查results3的use_gradient_stop设置
  2. 测试 use_gradient_stop=True vs False 的性能差异
""")
    elif max_val > 10.0:
        print(f"""
❌ BBox像素转换修复是**错误的**！！！

bboxes已经是像素坐标 (最大值={max_val:.1f})，
再次转换会导致数值错误 {max_val/640:.1f}×640 = {max_val:.0f} 倍！

当前BUG代码（ultralytics/utils/end_to_end_fourier_loss_improved.py 514-519行）:
  img_h, img_w = batch['img'].shape[2:]           # 640
  gt_bboxes_pixel[:, [0, 2]] *= img_w  # ❌ 错误！{max_val:.0f} * 640 = {max_val*640:.0f}
  gt_bboxes_pixel[:, [1, 3]] *= img_h  # ❌ 错误！

这会导致：
  - 傅里叶系数的缩放因子错误640倍
  - 傅里叶损失完全错误
  - 训练崩溃，性能从0.612降到0.460 (-25%)

🔧 立即修复方案：
  1. 注释掉第514-519行的BBox像素转换代码
  2. 重新训练
  3. 性能应该恢复到~0.60

修复命令:
  # 编辑 ultralytics/utils/end_to_end_fourier_loss_improved.py
  # 注释第514-519行
  
  python train_edgeaware_fourier_dualhead.py \\
      --cfg ultralytics/cfg/models/v8/yolov8-EdgeGuided-Fourier.yaml \\
      --name fixed_no_bbox_conversion \\
      --use_gradient_stop True \\
      --epochs 50
""")
    else:
        print(f"""
⚠️  无法明确判断 (max={max_val:.4f})

需要更多样本或手动检查数据集标注格式。
""")

else:
    print("❌ batch中没有'bboxes'键！")
    print(f"   可用的键: {list(batch.keys())}")

# 检查图像尺寸
if 'img' in batch:
    img = batch['img']
    print()
    print(f"🖼️  图像信息:")
    print(f"  shape: {img.shape}")
    print(f"  [batch_size, channels, height, width]")
    print(f"  = [{img.shape[0]}, {img.shape[1]}, {img.shape[2]}, {img.shape[3]}]")

print()
print("="*80)

