"""
EdgeAware-FIXED训练脚本 - Batch Size 8
关键修复：移除GSCNN的torch.no_grad()，让边缘特征可以学习
策略：使用更小的batch size避免OOM
"""
from ultralytics import YOLO
import torch

print("=" * 80)
print("🚀 EdgeAware-FIXED 训练 - GSCNN可学习版本")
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
1. ✅ 移除GSCNN的torch.no_grad()
   → GSCNN现在可以学习边缘特征
   → 边缘特征不再是噪声

2. ✅ 降低batch size: 16 → 8
   → 避免OOM (内存从500MB→5GB的问题)
   → 牺牲训练速度，换取模型性能

3. ✅ EdgeFusion重新启用
   → 可以学习如何使用边缘特征
   → 边缘增强真正发挥作用

4. ✅ 其他修复保留
   → IoU类型: EIoU → CIoU
   → TaskAlignedAssigner: topk=13, beta=4.0
   → 数值稳定性：三重防护策略
""")

print("\n" + "=" * 80)
print("【训练配置】")
print("=" * 80)

config = {
    "model": "ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml",
    "data": "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml",
    "epochs": 200,
    "batch": 8,  # ← 关键：降低到8，避免OOM
    "imgsz": 640,
    "device": 0,
    "patience": 50,
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "project": "runs/detect",
    "name": "edgeaware_gscnn_trainable",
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
✓ 内存使用: 预计5-8GB (可接受)
✓ 训练速度: 比batch=16慢约30-40%
✓ 性能预期: 
   - Recall应该显著提升 (目标: >30%)
   - 边缘特征现在可以学习，应该有助于检测
   - Epoch 10应该就能看到明显改善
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






