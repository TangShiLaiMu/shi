@echo off
chcp 65001 >nul
echo ============================================================
echo YOLOv8 傅里叶检测模型训练脚本
echo ============================================================
echo.

echo 开始训练傅里叶检测模型...
echo 模型: ultralytics/cfg/models/v8/yolov8-fourier.yaml
echo 数据: dataset_config_complete.yaml
echo 轮数: 100
echo 批次: 16
echo 图像尺寸: 640
echo 设备: 0
echo 项目: runs
echo 名称: standard_detection
echo.

echo 执行训练命令...
python -m ultralytics train ^
    model=ultralytics/cfg/models/v8/yolov8-fourier.yaml ^
    data=dataset_config_complete.yaml ^
    epochs=100 ^
    batch=16 ^
    imgsz=640 ^
    device=0 ^
    project=runs ^
    name=standard_detection ^
    pretrained=true ^
    optimizer=auto ^
    lr0=0.01 ^
    workers=0 ^
    weight_decay=0.0005 ^
    warmup_epochs=3.0 ^
    warmup_momentum=0.8 ^
    warmup_bias_lr=0.1 ^
    box=7.5 ^
    cls=0.5 ^
    dfl=1.5 ^
    pose=12.0 ^
    kobj=2.0 ^
    label_smoothing=0.0 ^
    nbs=64 ^
    overlap_mask=false ^
    mask_ratio=4 ^
    dropout=0.0 ^
    val=true ^
    plots=true ^
    exist_ok=true

echo.
echo 训练完成！
echo 模型保存在: runs/standard_detection/weights/
echo.
pause
