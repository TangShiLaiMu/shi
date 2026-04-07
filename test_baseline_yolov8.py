"""
测试baseline YOLOv8n性能
用于对比EdgeAware是否真的有改进
"""
from ultralytics import YOLO

print("=" * 80)
print("📊 YOLOv8n Baseline测试")
print("=" * 80)
print("""
目的: 验证数据集和训练设置是否正常
如果baseline Recall正常 → EdgeAware架构有问题
如果baseline Recall也很低 → 数据或配置问题
""")

config = {
    "model": "yolov8n.yaml",  # 标准YOLOv8n
    "data": "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml",
    "epochs": 20,  # 只训练20个epoch，快速验证
    "batch": 8,
    "imgsz": 640,
    "device": 0,
    "project": "runs/detect",
    "name": "yolov8n_baseline",
    "exist_ok": True,
    "pretrained": False,
    "verbose": True,
}

print("\n" + "=" * 80)
print("训练配置:")
print("=" * 80)
for key, value in config.items():
    print(f"  {key:<15}: {value}")

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

model = YOLO(config["model"])
results = model.train(
    data=config["data"],
    epochs=config["epochs"],
    batch=config["batch"],
    imgsz=config["imgsz"],
    device=config["device"],
    project=config["project"],
    name=config["name"],
    exist_ok=config["exist_ok"],
    pretrained=config["pretrained"],
    verbose=config["verbose"],
)

print("\n" + "=" * 80)
print("✅ Baseline测试完成！")
print("=" * 80)
print(f"\n查看结果: runs/detect/{config['name']}/")
print("\n对比标准:")
print("  Epoch 1 Recall应该>5%")
print("  Epoch 10 Recall应该>30%")
print("  Epoch 20 Recall应该>45%")





