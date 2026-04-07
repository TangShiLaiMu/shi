import sys, torch
sys.path.insert(0, 'ultralytics-main')
from ultralytics import YOLO

model = YOLO('ultralytics-main/ultralytics/cfg/models/11/yolo11n-Edge-Fourier.yaml')

# 1. stride 检查
print("=== Stride 检查 ===")
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ in ('Detect', 'FTInfer'):
        print(f"  {m.__class__.__name__} (layer {i}) stride: {m.stride.tolist()}")

# 2. 损失初始化
model.model.train()
crit = model.model.init_criterion()
print("\n=== 损失函数参数 ===")
print(f"  type:    {type(crit).__name__}")
print(f"  reg_max: {crit.reg_max}  (expected 16)")
print(f"  nc:      {crit.nc}       (expected 3)")
print(f"  no:      {crit.no}       (expected 67=3+16*4)")
print(f"  stride:  {crit.stride.tolist()}")
print(f"  use_dfl: {crit.use_dfl}")

# 3. 前向 + 损失（空batch）
print("\n=== 空 batch 损失测试 ===")
batch = {
    'img': torch.zeros(2, 3, 640, 640),
    'cls': torch.zeros(0, 1),
    'bboxes': torch.zeros(0, 4),
    'batch_idx': torch.zeros(0),
}
loss, items = model.model(batch)
print(f"  总损失: {loss.item():.4f}")
print(f"  box={items[0].item():.4f}  cls={items[1].item():.4f}  dfl={items[2].item():.4f}")
print("  (空batch: box=0, dfl=0 是正常的)")
