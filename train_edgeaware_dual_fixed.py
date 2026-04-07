"""
EdgeAware 双检测头训练脚本 - 使用修复后的loss.py和tal.py
模型：yolov8-EdgeAware.yaml (Detect + FTInfer)
损失：ImprovedFourierDetectionLoss
关键修复：
1. ✅ loss.py split顺序修复
2. ✅ tal.py anchor选择修复
3. ✅ GSCNN可学习（移除torch.no_grad）
"""
from ultralytics import YOLO
import torch

print("=" * 80)
print("🚀 EdgeAware 双检测头训练 - 完整修复版本")
print("=" * 80)

# 检查CUDA可用性
print(f"\n✓ CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

print("\n" + "=" * 80)
print("【关键修复】")
print("=" * 80)
print("""
1. ✅ loss.py split顺序修复
   → pred_distri, pred_scores = ...split((self.reg_max * 4, self.nc), 1)
   → cls_loss: 4223 → 正常值 (~5-6)

2. ✅ tal.py anchor选择修复
   → return bbox_deltas.amin(3).gt_(eps)
   → 只选择bbox内的anchor

3. ✅ TaskAlignedAssigner参数修复
   → topk=10, beta=6.0 (官方默认值)

4. ✅ IoU类型修复
   → EIoU → CIoU

5. ✅ GSCNN可学习
   → 移除torch.no_grad()
   → 边缘特征可以训练

6. ✅ 傅里叶损失启用
   → ImprovedFourierDetectionLoss
   → ft_coef_weight=0.01, ft_xy_weight=0.25
""")

print("\n" + "=" * 80)
print("【双检测头架构】")
print("=" * 80)
print("""
📌 标准检测分支:
  - Detect头（Layer 24）
  - 输出: [nc, 4, 16] (类别, bbox, 分布)
  
📌 傅里叶推理分支:
  - FTInfer头（Layer 35）
  - 输出: [nc, 4, 2*ft_coef] (类别, bbox, 傅里叶系数)
  
📌 损失函数:
  - 检测损失: box_loss + cls_loss + dfl_loss
  - 傅里叶损失: ft_xy_loss + ft_coef_loss
  - 总损失: det_loss + ft_xy_weight*xy_loss + ft_coef_weight*coef_loss
""")

print("\n" + "=" * 80)
print("【训练配置】")
print("=" * 80)

config = {
    "model": "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml",  # 双头模型
    "data": "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml",
    "epochs": 200,
    "batch": 8,  # 降低batch size避免OOM
    "imgsz": 640,
    "device": 0,
    "patience": 50,
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "project": "runs/detect",
    "name": "edgeaware_dual_fixed",
    "exist_ok": True,
    "pretrained": False,
    "verbose": True,
    "cos_lr": True,
    "close_mosaic": 10,
}

for key, value in config.items():
    print(f"  {key:<15}: {value}")

print("\n" + "=" * 80)
print("【预期效果】")
print("=" * 80)
print("""
✓ 内存使用: 预计 6-10GB (双头模型更大)
✓ 训练速度: 比单头慢约 20-30%

✓ 损失监控:
   Epoch 1:
   - box_loss: ~3.7
   - cls_loss: ~5.3   ← 不再是 4223！
   - dfl_loss: ~3.8
   - ft_xy_loss: ~0.5  ← 傅里叶中心点损失
   - ft_coef_loss: ~2.0 ← 傅里叶系数损失
   - Recall: >5%

   Epoch 10:
   - Recall: >30%
   - mAP50: >20%
   
✓ 傅里叶损失应该有值（不再是0）:
   - ft_xy_loss > 0
   - ft_coef_loss > 0
""")

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

# 创建模型
model = YOLO(config["model"])

# 开始训练
results = model.train(
    data=config["data"],
    epochs=config["epochs"],
    batch=config["batch"],
    imgsz=config["imgsz"],
    device=config["device"],
    patience=config["patience"],
    optimizer=config["optimizer"],
    lr0=config["lr0"],
    momentum=config["momentum"],
    weight_decay=config["weight_decay"],
    project=config["project"],
    name=config["name"],
    exist_ok=config["exist_ok"],
    pretrained=config["pretrained"],
    verbose=config["verbose"],
    cos_lr=config["cos_lr"],
    close_mosaic=config["close_mosaic"],
)

print("\n" + "=" * 80)
print("训练完成！")
print("=" * 80)
print(f"\n✓ 最佳权重: {config['project']}/{config['name']}/weights/best.pt")
print(f"✓ 最新权重: {config['project']}/{config['name']}/weights/last.pt")



